# Local Text-to-SQL Assistant (QLoRA + FastAPI + Streamlit)

A domain-specific Small Language Model (`Qwen2.5-Coder-3B-Instruct`) fine-tuned using **4-bit QLoRA** for Natural Language to SQL generation, served locally via **Ollama (GGUF)** behind a **FastAPI** backend with AST-based read-only SQL guardrails and a **Streamlit** UI.

## Project Progress
- [x] Day 1: Dataset preparation, evaluation harness & zero-shot/few-shot baselines
- [ ] Day 2: QLoRA fine-tuning & hyperparameter ablation
- [ ] Day 3: Post-training benchmarking, error analysis & GGUF export
- [ ] Day 4: FastAPI backend & `sqlglot` read-only guardrails
- [ ] Day 5: Streamlit UI & demo