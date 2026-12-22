"""
FastAPI backend connecting Streamlit UI -> Local Ollama (QLoRA GGUF) -> SQLite.
"""

import sqlite3
import time
from pathlib import Path

import requests
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from backend.db_utils import (
    ACTIVE_DB_DIR,
    ensure_db_dir,
    execute_readonly_sql,
    get_schema_info,
    register_csv_bytes,
    register_sqlite_bytes,
)
from backend.guardrails import validate_and_limit_sql

OLLAMA_URL = "http://localhost:11434"
MODEL_NAME = "sql-assistant"

SYSTEM_PROMPT = (
    "You are a SQLite expert. Given the database schema and a question, "
    "write ONLY a valid SQLite SQL query. Do not include explanations or markdown."
)

app = FastAPI(title="Local Text-to-SQL API (QLoRA + Ollama)", version="1.0.0")


class QueryRequest(BaseModel):
    db_id: str
    question: str


def resolve_db_path(db_id: str) -> Path:
    ensure_db_dir()
    candidate = ACTIVE_DB_DIR / f"{db_id}.sqlite"
    if not candidate.exists():
        raise HTTPException(status_code=404, detail=f"Database '{db_id}' not found.")
    return candidate


def call_ollama(schema_ddl: str, question: str) -> tuple[str, float]:
    """Calls local Ollama server using the exact training prompt format."""
    user_prompt = f"Schema:\n{schema_ddl}\n\nQuestion:\n{question.strip()}"
    payload = {
        "model": MODEL_NAME,
        "system": SYSTEM_PROMPT,
        "prompt": user_prompt,
        "stream": False,
        "options": {"temperature": 0, "num_predict": 180},
    }
    t0 = time.perf_counter()
    try:
        resp = requests.post(f"{OLLAMA_URL}/api/generate", json=payload, timeout=60)
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Could not reach local Ollama at {OLLAMA_URL}. Is Ollama running? ({exc})",
        ) from exc

    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    return resp.json().get("response", ""), latency_ms


@app.get("/health")
def health():
    ollama_ok = False
    model_loaded = False
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3)
        if r.ok:
            ollama_ok = True
            models = [m.get("name", "") for m in r.json().get("models", [])]
            model_loaded = any(m.startswith(MODEL_NAME) for m in models)
    except requests.RequestException:
        pass
    return {"status": "ok", "ollama_running": ollama_ok, "model_ready": model_loaded}


@app.get("/databases")
def list_databases():
    db_dir = ensure_db_dir()
    dbs = sorted(p.stem for p in db_dir.glob("*.sqlite"))
    return {"databases": dbs}


@app.get("/databases/{db_id}/schema")
def get_database_schema(db_id: str):
    db_path = resolve_db_path(db_id)
    return {"db_id": db_id, **get_schema_info(db_path)}


@app.post("/upload-db")
async def upload_database(file: UploadFile = File(...)):
    content = await file.read()
    filename = file.filename or "uploaded.csv"
    ext = Path(filename).suffix.lower()

    try:
        if ext == ".csv":
            db_id, db_path = register_csv_bytes(content, filename)
        elif ext in (".sqlite", ".db"):
            db_id, db_path = register_sqlite_bytes(content, filename)
        else:
            raise HTTPException(
                status_code=400,
                detail="Unsupported file type. Please upload .csv, .sqlite, or .db",
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {"db_id": db_id, **get_schema_info(db_path)}


@app.post("/query")
def query_database(req: QueryRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    db_path = resolve_db_path(req.db_id)
    schema_info = get_schema_info(db_path)

    raw_sql, llm_ms = call_ollama(schema_info["schema_ddl"], req.question)

    try:
        safe_sql = validate_and_limit_sql(raw_sql)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail={"error": f"Guardrail blocked query: {exc}", "generated_sql": raw_sql},
        ) from exc

    t0 = time.perf_counter()
    try:
        result = execute_readonly_sql(db_path, safe_sql)
    except sqlite3.Error as exc:
        raise HTTPException(
            status_code=400,
            detail={"error": f"SQLite execution error: {exc}", "generated_sql": safe_sql},
        ) from exc
    db_ms = round((time.perf_counter() - t0) * 1000, 1)

    return {
        "db_id": req.db_id,
        "question": req.question,
        "sql": safe_sql,
        "llm_latency_ms": llm_ms,
        "db_latency_ms": db_ms,
        **result,
    }