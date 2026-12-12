"""
Evaluates predicted SQL queries against ground truth using:
1. Syntax Validity (via sqlglot SQLite parser)
2. Schema & Execution Validity (via in-memory sqlite3 with synthetic rows)
3. Exact Execution Match (comparing result sets on the seeded SQLite DB)
"""

import json
import re
import sqlite3
from pathlib import Path
import sqlglot


def clean_sql(raw_output: str) -> str:
    """Strips markdown fences or extra whitespace from LLM output."""
    text = raw_output.strip()
    # Remove ```sql ... ``` blocks if present
    fence_match = re.search(r"```(?:sql)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()
    # Keep only up to the first semicolon if model added trailing text
    if ";" in text:
        text = text.split(";")[0].strip() + ";"
    return text


def is_syntax_valid(sql: str) -> bool:
    """Checks if SQL parses cleanly under SQLite grammar."""
    if not sql:
        return False
    try:
        sqlglot.parse_one(sql, read="sqlite")
        return True
    except Exception:
        return False


def build_seeded_db(schema_ddl: str) -> sqlite3.Connection:
    """Creates an in-memory SQLite DB from DDL and inserts 5 deterministic rows per table."""
    conn = sqlite3.connect(":memory:")
    conn.executescript(schema_ddl)

    tables = [
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table';"
        ).fetchall()
    ]

    for table in tables:
        cols = conn.execute(f'PRAGMA table_info("{table}");').fetchall()
        if not cols:
            continue
        placeholders = ", ".join(["?"] * len(cols))
        col_names = ", ".join([f'"{c[1]}"' for c in cols])
        insert_sql = f'INSERT INTO "{table}" ({col_names}) VALUES ({placeholders});'

        for row_idx in range(1, 6):
            values = []
            for _, col_name, col_type, *_ in cols:
                ctype = (col_type or "").upper()
                if any(k in ctype for k in ("INT", "NUM", "BOOL")):
                    values.append(row_idx * 10)
                elif any(k in ctype for k in ("REAL", "FLOAT", "DOUBLE", "DEC")):
                    values.append(row_idx * 1.5)
                else:
                    values.append(f"{col_name}_{row_idx}")
            try:
                conn.execute(insert_sql, values)
            except sqlite3.Error:
                pass  # Skip constraints that reject synthetic values
    conn.commit()
    return conn


def evaluate_predictions(predictions: list[dict]) -> dict:
    """
    Each item in `predictions` must have:
      - 'context': CREATE TABLE schema
      - 'ground_truth': gold SQL
      - 'prediction': model-generated SQL
    """
    total = len(predictions)
    syntax_ok = 0
    exec_ok = 0
    exec_match = 0
    ast_match = 0

    for item in predictions:
        pred_sql = clean_sql(item["prediction"])
        gold_sql = clean_sql(item["ground_truth"])

        # 1. Syntax check
        if is_syntax_valid(pred_sql):
            syntax_ok += 1

        # 2. Canonical AST match (normalized SQL comparison)
        try:
            pred_norm = sqlglot.parse_one(pred_sql, read="sqlite").sql(dialect="sqlite").lower()
            gold_norm = sqlglot.parse_one(gold_sql, read="sqlite").sql(dialect="sqlite").lower()
            if pred_norm == gold_norm:
                ast_match += 1
        except Exception:
            pass

        # 3. In-memory SQLite execution check
        try:
            conn = build_seeded_db(item["context"])
            gold_rows = conn.execute(gold_sql).fetchall()
            try:
                pred_rows = conn.execute(pred_sql).fetchall()
                exec_ok += 1
                if sorted(map(str, pred_rows)) == sorted(map(str, gold_rows)):
                    exec_match += 1
            except sqlite3.Error:
                pass
            conn.close()
        except sqlite3.Error:
            pass

    return {
        "total": total,
        "syntax_validity_pct": round(100 * syntax_ok / total, 2) if total else 0.0,
        "sqlite_executable_pct": round(100 * exec_ok / total, 2) if total else 0.0,
        "execution_match_pct": round(100 * exec_match / total, 2) if total else 0.0,
        "ast_exact_match_pct": round(100 * ast_match / total, 2) if total else 0.0,
    }


if __name__ == "__main__":
    # Quick self-test using test.jsonl where ground_truth == prediction (should score ~100%)
    test_path = Path("data/test.jsonl")
    samples = [json.loads(line) for line in test_path.read_text(encoding="utf-8").splitlines()[:50]]
    oracle_preds = [
        {"context": s["context"], "ground_truth": s["assistant"], "prediction": s["assistant"]}
        for s in samples
    ]
    print("Sanity check (oracle predictions on 50 test rows):")
    print(json.dumps(evaluate_predictions(oracle_preds), indent=2))