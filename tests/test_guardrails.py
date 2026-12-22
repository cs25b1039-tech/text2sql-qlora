import pytest
from backend.db_utils import execute_readonly_sql, register_csv_bytes
from backend.guardrails import validate_and_limit_sql


def test_allows_valid_select_and_adds_limit():
    sql = validate_and_limit_sql("```sql\nSELECT name FROM employees WHERE salary > 50000;\n```")
    assert sql.upper().startswith("SELECT NAME FROM EMPLOYEES")
    assert "LIMIT 500" in sql.upper()


def test_preserves_existing_limit():
    sql = validate_and_limit_sql("SELECT name FROM employees LIMIT 5;")
    assert "LIMIT 5" in sql.upper()
    assert "LIMIT 500" not in sql.upper()


@pytest.mark.parametrize(
    "unsafe_sql",
    [
        "DROP TABLE employees;",
        "DELETE FROM employees WHERE id = 1;",
        "UPDATE employees SET salary = 0;",
        "INSERT INTO employees VALUES (1, 'x', 10);",
        "SELECT * FROM employees; DROP TABLE employees;",
        "PRAGMA table_info(employees);",
    ],
)
def test_blocks_unsafe_queries(unsafe_sql):
    with pytest.raises(ValueError):
        validate_and_limit_sql(unsafe_sql)


def test_csv_registration_and_readonly_query(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.db_utils.ACTIVE_DB_DIR", tmp_path)
    csv_data = b"name,dept,salary\nAlice,Eng,90000\nBob,Sales,70000\n"
    db_id, db_path = register_csv_bytes(csv_data, "staff.csv")
    assert db_id == "staff"

    res = execute_readonly_sql(db_path, "SELECT name FROM staff WHERE salary > 80000;")
    assert res["columns"] == ["name"]
    assert res["rows"] == [["Alice"]]