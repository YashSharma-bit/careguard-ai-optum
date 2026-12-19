from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.agent import run_careguard_query
from app.eval_suite import run_evaluation

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

app = FastAPI(
    title="CareGuard AI",
    description="Healthcare Policy RAG, PHI Guardrails, HITL Controls & Evaluation Platform",
    version="1.0.0",
)

audit_log: list[dict[str, Any]] = []


class AskRequest(BaseModel):
    query: str = Field(..., min_length=5, max_length=2000)


@app.get("/", include_in_schema=False)
def ui() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "careguard-ai"}


@app.post("/api/ask")
def ask_policy_agent(payload: AskRequest) -> dict[str, Any]:
    res = run_careguard_query(payload.query)
    entry = {
        "id": len(audit_log) + 1,
        **res.model_dump(),
        "hitl_status": "PENDING_REVIEW" if res.requires_human_review else "AUTO_CLEARED",
    }
    audit_log.append(entry)
    return entry


@app.post("/api/hitl/{entry_id}/approve")
def approve_hitl(entry_id: int) -> dict[str, Any]:
    for entry in audit_log:
        if entry["id"] == entry_id:
            entry["hitl_status"] = "APPROVED_BY_CLINICIAN"
            return entry
    raise HTTPException(status_code=404, detail="Audit entry not found")


@app.get("/api/audit-logs")
def get_audit_logs() -> list[dict[str, Any]]:
    return list(reversed(audit_log[-25:]))


@app.get("/api/eval-metrics")
def get_eval_metrics() -> dict[str, Any]:
    return asdict(run_evaluation())
