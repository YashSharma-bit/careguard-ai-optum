# CareGuard AI — Healthcare Policy RAG, Guardrails & Evaluation Platform

A healthcare Generative AI and agentic RAG platform built with **Python**, **LangGraph**, **LangChain + FAISS**, **FastAPI (OpenAPI)**, **HIPAA PHI Redaction Guardrails**, **Human-in-the-Loop (HITL) Escalation**, and an automated **RAG Evaluation Suite**.

## Architecture
- **Stateful LangGraph Agent (`app/agent.py`):** `redact_phi -> retrieve_policies -> generate_answer -> guardrail_check`
- **LangChain + FAISS Semantic Search (`app/rag.py`):** Indexes healthcare policy Markdown documents (`knowledge_base/*.md`) using OpenAI embeddings when `OPENAI_API_KEY` is configured or deterministic local embeddings offline.
- **Responsible AI & HIPAA Guardrails (`app/guardrails.py`):** Masks SSNs, Member IDs, DOBs, phone numbers, and emails prior to LLM calls/audit logging, and escalates clinical red flags, claim denials, or low-confidence matches to a HITL review queue.
- **Evaluation Framework (`app/eval_suite.py`):** Measures `Recall@2`, `HITL Guardrail Accuracy`, `PHI Redaction Accuracy`, and `p95 Latency`.

## Quickstart
```powershell
cd C:\Users\shaya\.gemini\antigravity\scratch\careguard-ai-optum
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m app.eval_suite
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```
