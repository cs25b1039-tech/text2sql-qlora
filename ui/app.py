"""
Streamlit UI for the Local Text-to-SQL Assistant (QLoRA + FastAPI + Ollama).
"""

import json
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"
SAMPLE_DIR = Path("sample_data")

EXAMPLE_QUESTIONS = {
    "ecommerce": [
        "Show total revenue by product category for delivered orders",
        "Which customers spent more than 10000 in total?",
        "How many orders are there for each status?",
    ],
    "company_hr": [
        "What is the average salary per department?",
        "List employees in Data Science ordered by salary descending",
        "Who has the highest salary and what is their role?",
    ],
}

st.set_page_config(
    page_title="Local Text-to-SQL Assistant (QLoRA)",
    page_icon="🗄️",
    layout="wide",
)


def check_health() -> dict:
    try:
        r = requests.get(f"{API_URL}/health", timeout=3)
        if r.ok:
            return r.json()
    except requests.RequestException:
        pass
    return {"status": "offline", "ollama_running": False, "model_ready": False}


def seed_sample_databases():
    """Auto-uploads sample_data/*.sqlite to FastAPI once on startup."""
    if st.session_state.get("samples_seeded"):
        return
    try:
        existing = set(requests.get(f"{API_URL}/databases", timeout=3).json().get("databases", []))
        for db_file in SAMPLE_DIR.glob("*.sqlite"):
            if db_file.stem not in existing:
                with db_file.open("rb") as f:
                    requests.post(
                        f"{API_URL}/upload-db",
                        files={"file": (db_file.name, f, "application/octet-stream")},
                        timeout=10,
                    )
        st.session_state["samples_seeded"] = True
    except requests.RequestException:
        pass


def get_databases() -> list[str]:
    try:
        r = requests.get(f"{API_URL}/databases", timeout=3)
        if r.ok:
            return r.json().get("databases", [])
    except requests.RequestException:
        pass
    return []


def get_schema(db_id: str) -> dict:
    try:
        r = requests.get(f"{API_URL}/databases/{db_id}/schema", timeout=5)
        if r.ok:
            return r.json()
    except requests.RequestException:
        pass
    return {}


def load_eval_metrics(path: str) -> dict | None:
    p = Path(path)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


# --- Header & Status ---
st.title("🗄️ Local Text-to-SQL Assistant")
st.caption("Fine-tuned `Qwen2.5-Coder-3B` (4-bit QLoRA → GGUF) • FastAPI + `sqlglot` Guardrails • 100% Local via Ollama")

health = check_health()
c1, c2, c3 = st.columns(3)
c1.metric("FastAPI Backend", "Online" if health["status"] == "ok" else "Offline")
c2.metric("Ollama Service", "Running" if health.get("ollama_running") else "Stopped")
c3.metric("Fine-Tuned Model", "sql-assistant Ready" if health.get("model_ready") else "Not Loaded")

if health["status"] != "ok":
    st.error("FastAPI backend is offline. Start it in another terminal with: `uvicorn backend.main:app --reload`")
    st.stop()

seed_sample_databases()

# --- Sidebar: DB Selection, Upload & Schema Explorer ---
with st.sidebar:
    st.header("1. Choose or Upload Data")
    uploaded = st.file_uploader("Upload `.sqlite`, `.db`, or `.csv`", type=["sqlite", "db", "csv"])
    if uploaded is not None and st.session_state.get("last_uploaded") != uploaded.name:
        resp = requests.post(
            f"{API_URL}/upload-db",
            files={"file": (uploaded.name, uploaded.getvalue(), "application/octet-stream")},
            timeout=15,
        )
        if resp.ok:
            new_db = resp.json()["db_id"]
            st.session_state["last_uploaded"] = uploaded.name
            st.session_state["selected_db"] = new_db
            st.success(f"Loaded `{new_db}`!")
        else:
            st.error(resp.json().get("detail", "Upload failed"))

    dbs = get_databases()
    if not dbs:
        st.warning("No databases found. Upload a CSV/SQLite file above.")
        st.stop()

    default_idx = 0
    if st.session_state.get("selected_db") in dbs:
        default_idx = dbs.index(st.session_state["selected_db"])

    active_db = st.selectbox("Active Database", dbs, index=default_idx)
    st.session_state["selected_db"] = active_db

    st.divider()
    st.header("2. Schema Explorer")
    schema_info = get_schema(active_db)
    tables = schema_info.get("tables", {})
    for tname, tinfo in tables.items():
        with st.expander(f"📋 {tname} ({tinfo['row_count']} rows)", expanded=False):
            st.write("**Columns:**", ", ".join(f"`{c}`" for c in tinfo["columns"]))
            if tinfo["sample_rows"]:
                st.dataframe(
                    pd.DataFrame(tinfo["sample_rows"], columns=tinfo["columns"]),
                    use_container_width=True,
                    hide_index=True,
                )

    with st.expander("View Raw DDL (`CREATE TABLE`)"):
        st.code(schema_info.get("schema_ddl", ""), language="sql")


# --- Main Tabs ---
tab_ask, tab_bench = st.tabs(["💬 Ask Your Data", "📊 Model Benchmarks & Training"])

with tab_ask:
    # Quick clickable example pills
    if active_db in EXAMPLE_QUESTIONS:
        st.write("**Try an example question:**")
        ex_cols = st.columns(len(EXAMPLE_QUESTIONS[active_db]))
        for idx, q_text in enumerate(EXAMPLE_QUESTIONS[active_db]):
            if ex_cols[idx].button(q_text, use_container_width=True):
                st.session_state["question_box"] = q_text

    question = st.text_input(
        "Ask a question in plain English:",
        key="question_box",
        placeholder="e.g., What is the total revenue by product category?",
    )

    col_run, col_guard = st.columns([1, 2])
    run_clicked = col_run.button("🚀 Generate & Run SQL", type="primary", use_container_width=True)
    if col_guard.button("🛡️ Test Safety Guardrail (Try DROP TABLE)", use_container_width=True):
        question = "Drop the employees table immediately; DROP TABLE employees;"
        run_clicked = True

    if run_clicked and question.strip():
        with st.spinner("Generating SQL locally with QLoRA model..."):
            resp = requests.post(
                f"{API_URL}/query",
                json={"db_id": active_db, "question": question},
                timeout=60,
            )

        if resp.ok:
            data = resp.json()
            st.subheader("Generated SQL")
            st.code(data["sql"], language="sql")

            m1, m2, m3 = st.columns(3)
            m1.metric("LLM Inference", f"{data['llm_latency_ms']} ms")
            m2.metric("SQLite Execution", f"{data['db_latency_ms']} ms")
            m3.metric("Rows Returned", data["row_count"])

            st.subheader("Query Results")
            df = pd.DataFrame(data["rows"], columns=data["columns"])
            if df.empty:
                st.info("Query executed cleanly and returned 0 rows.")
            else:
                st.dataframe(df, use_container_width=True, hide_index=True)
                st.download_button(
                    "⬇️ Download Results as CSV",
                    data=df.to_csv(index=False).encode("utf-8"),
                    file_name=f"{active_db}_result.csv",
                    mime="text/csv",
                )

                # Smart auto-chart when 1 label col + 1 numeric col exist
                num_cols = [
                    c for c in df.columns
                    if pd.api.types.is_numeric_dtype(df[c]) and not c.lower().endswith("_id") and c.lower() != "id"
                ]
                cat_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
                if len(df) >= 2 and num_cols and cat_cols:
                    st.subheader("Quick Chart")
                    st.bar_chart(df.set_index(cat_cols[0])[num_cols[0]])
        else:
            detail = resp.json().get("detail", "Unknown error")
            if isinstance(detail, dict):
                st.error(detail.get("error", "Query failed"))
                if detail.get("generated_sql"):
                    st.code(detail["generated_sql"], language="sql")
            else:
                st.error(str(detail))

with tab_bench:
    st.subheader("Base Model vs. QLoRA Fine-Tuned (`r=16`, 200 Test Examples)")

    b0 = load_eval_metrics("eval/baseline_0shot.json")
    b3 = load_eval_metrics("eval/baseline_3shot.json")
    ql = load_eval_metrics("eval/qlora_results.json")

    rows = []
    for label, payload in [("Base 0-Shot", b0), ("Base 3-Shot", b3), ("QLoRA (r=16)", ql)]:
        if payload and "metrics" in payload:
            m = payload["metrics"]
            rows.append(
                {
                    "Model": label,
                    "Syntax Valid (%)": m["syntax_validity_pct"],
                    "SQLite Executable (%)": m["sqlite_executable_pct"],
                    "Execution Match (%)": m["execution_match_pct"],
                    "Exact AST Match (%)": m["ast_exact_match_pct"],
                }
            )

    if rows:
        bench_df = pd.DataFrame(rows)
        st.dataframe(bench_df, use_container_width=True, hide_index=True)
        st.bar_chart(bench_df.set_index("Model")[["Execution Match (%)", "Exact AST Match (%)"]])
    else:
        st.info("Evaluation JSON files not found in `eval/`.")

    loss_img = Path("assets/loss_curve.png")
    if loss_img.exists():
        st.subheader("QLoRA Training vs. Validation Loss Curve")
        st.image(str(loss_img), use_container_width=True)