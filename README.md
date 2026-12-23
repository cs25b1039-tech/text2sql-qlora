# Local Text-to-SQL Assistant (QLoRA + FastAPI + Streamlit)

![CI Tests](https://github.com/cs25b1039-tech/text2sql-qlora/actions/workflows/ci.yml/badge.svg)

A domain-specific Small Language Model (`Qwen2.5-Coder-3B-Instruct`) fine-tuned using **4-bit QLoRA** (`NF4` + completion-only loss masking) to translate natural language questions into read-only SQLite queries—quantized to **4-bit GGUF** and served **100% locally** via **Ollama**, **FastAPI**, and **Streamlit**.

---

## Architecture

```text
[ Streamlit UI (localhost:8501) ]
        │  Upload .csv/.sqlite, inspect schemas, ask English questions
        ▼
[ FastAPI Backend (localhost:8000) ]
        ├── Schema Extractor (sqlite3 / pandas)
        ├── Local Inference ──> [ Ollama (localhost:11434) — QLoRA 4-bit GGUF ]
        └── Read-Only Guardrail (sqlglot AST check + ?mode=ro SQLite URI)
```

---

## Benchmark Results (200 Held-Out Test Examples)

| Model | Syntax Valid (%) | SQLite Executable (%) | Execution Match (%) | **Exact AST Match (%)** |
| :--- | :---: | :---: | :---: | :---: |
| Base `Qwen2.5-Coder-3B` (0-Shot) | 100.0% | 96.0% | 89.5% | 4.0% |
| Base `Qwen2.5-Coder-3B` (3-Shot) | 100.0% | 96.0% | 89.0% | 6.0% |
| **QLoRA Fine-Tuned (`r=16`, 3k rows)** | **100.0%** | **97.0%** | **93.0%** | **78.0%** |

### Key Takeaways & Error Analysis
- **+72 percentage point jump in Exact AST Match** (`4.0% → 78.0%`) after 1 epoch of QLoRA training with completion-only `-100` loss masking on `q/k/v/o_proj` and `gate/up/down_proj` (0.96% trainable parameters).
- **Primary Remaining Failure Mode:** Minor SQLite literal quoting mismatches (e.g., `WHERE year = "2009"` vs `WHERE year = 2009`) and occasional extra column selection on ambiguous prompts.

![Training Loss Curve](assets/loss_curve.png)

---

## Run Locally on Windows

### Prerequisites
- Python 3.10+
- [Ollama for Windows](https://ollama.com/download)
- Quantized GGUF weights placed at `models/qwen-sql-q4_k_m.gguf`

### Setup & Launch
```powershell
# 1. Create virtual environment & install dependencies
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Register your quantized model in Ollama
ollama create sql-assistant -f Modelfile

# 3. Generate sample databases
python sample_data/create_samples.py

# 4. Terminal 1 — Start FastAPI backend
uvicorn backend.main:app --reload

# 5. Terminal 2 — Start Streamlit UI
streamlit run ui/app.py
```

Open **`http://localhost:8501`** in your browser!

---

## Running Tests
```powershell
pytest -v
```