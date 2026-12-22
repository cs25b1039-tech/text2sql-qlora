"""
AST-based SQL safety guardrails using sqlglot.
Ensures LLM-generated SQL is strictly a single read-only SELECT query.
"""

import re
import sqlglot
from sqlglot import exp

FORBIDDEN_NODES = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Alter,
    exp.Create,
    exp.Command,
    exp.Pragma,
)


def clean_sql(raw_output: str) -> str:
    """Strips markdown code fences and outer whitespace."""
    text = raw_output.strip()
    fence_match = re.search(r"```(?:sql)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()
    return text


def validate_and_limit_sql(raw_sql: str, max_rows: int = 500) -> str:
    """
    Validates that `raw_sql` parses into exactly ONE read-only SELECT/UNION query,
    blocks write/DDL operations, and injects a LIMIT if none is present.
    Raises ValueError if unsafe or invalid.
    """
    cleaned = clean_sql(raw_sql)
    if not cleaned:
        raise ValueError("Model returned an empty SQL query.")

    try:
        statements = sqlglot.parse(cleaned, read="sqlite")
    except Exception as exc:
        raise ValueError(f"Invalid SQL syntax: {exc}") from exc

    statements = [s for s in statements if s is not None]
    if len(statements) != 1:
        raise ValueError("Only a single SQL statement is allowed.")

    stmt = statements[0]
    if not isinstance(stmt, (exp.Select, exp.Union)):
        raise ValueError(f"Blocked non-SELECT query type: {type(stmt).__name__}")

    for node in stmt.walk():
        if isinstance(node, FORBIDDEN_NODES):
            raise ValueError(f"Blocked unsafe SQL operation: {type(node).__name__}")

    # Prevent huge queries from freezing the UI
    if isinstance(stmt, exp.Select) and stmt.args.get("limit") is None:
        stmt = stmt.limit(max_rows)

    return stmt.sql(dialect="sqlite")

