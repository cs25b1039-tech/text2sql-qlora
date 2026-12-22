"""
Database utilities for registering SQLite/CSV files, extracting CREATE TABLE DDL,
and executing read-only SQLite queries safely.
"""

import re
import sqlite3
from pathlib import Path
import pandas as pd

ACTIVE_DB_DIR = Path("data/active_dbs")


def ensure_db_dir() -> Path:
    ACTIVE_DB_DIR.mkdir(parents=True, exist_ok=True)
    return ACTIVE_DB_DIR


def sanitize_identifier(name: str) -> str:
    """Converts messy filenames or column headers into clean SQLite identifiers."""
    cleaned = re.sub(r"[^a-zA-Z0-9_]", "_", name.strip())
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"t_{cleaned}"
    return cleaned.lower()


def register_sqlite_bytes(file_bytes: bytes, filename: str) -> tuple[str, Path]:
    """Saves an uploaded .sqlite/.db file and verifies it is a valid SQLite database."""
    db_dir = ensure_db_dir()
    db_id = sanitize_identifier(Path(filename).stem)
    db_path = db_dir / f"{db_id}.sqlite"
    db_path.write_bytes(file_bytes)

    # Verify it opens cleanly as SQLite
    conn = sqlite3.connect(db_path)
    tables = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
    ).fetchall()
    conn.close()
    if not tables:
        db_path.unlink(missing_ok=True)
        raise ValueError("Uploaded SQLite file contains no user tables.")

    return db_id, db_path


def register_csv_bytes(file_bytes: bytes, filename: str) -> tuple[str, Path]:
    """Converts an uploaded .csv file into a queryable SQLite database."""
    db_dir = ensure_db_dir()
    stem = sanitize_identifier(Path(filename).stem)
    db_path = db_dir / f"{stem}.sqlite"

    from io import BytesIO

    df = pd.read_csv(BytesIO(file_bytes))
    if df.empty:
        raise ValueError("Uploaded CSV file is empty.")

    # Clean column names so generated SQL has no awkward spaces/symbols
    df.columns = [sanitize_identifier(str(col)) for col in df.columns]

    conn = sqlite3.connect(db_path)
    df.to_sql(stem, conn, if_exists="replace", index=False)
    conn.close()
    return stem, db_path


def get_schema_info(db_path: Path) -> dict:
    """Extracts CREATE TABLE DDL, table names, and 5-row previews."""
    conn = sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True)
    rows = conn.execute(
        "SELECT name, sql FROM sqlite_master "
        "WHERE type='table' AND sql IS NOT NULL AND name NOT LIKE 'sqlite_%';"
    ).fetchall()

    ddl_parts = []
    tables_preview = {}
    for table_name, ddl in rows:
        ddl_parts.append(ddl.strip() + ";")
        cur = conn.execute(f'SELECT * FROM "{table_name}" LIMIT 5;')
        cols = [d[0] for d in cur.description] if cur.description else []
        sample_rows = [list(r) for r in cur.fetchall()]
        total_rows = conn.execute(f'SELECT COUNT(*) FROM "{table_name}";').fetchone()[0]
        tables_preview[table_name] = {
            "columns": cols,
            "sample_rows": sample_rows,
            "row_count": total_rows,
        }

    conn.close()
    return {
        "schema_ddl": "\n\n".join(ddl_parts),
        "tables": tables_preview,
    }


def execute_readonly_sql(db_path: Path, sql: str) -> dict:
    """Executes SQL using SQLite's OS-level read-only URI mode."""
    conn = sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True, timeout=5.0)
    try:
        cur = conn.execute(sql)
        columns = [desc[0] for desc in cur.description] if cur.description else []
        rows = [list(r) for r in cur.fetchall()]
        return {"columns": columns, "rows": rows, "row_count": len(rows)}
    finally:
        conn.close()