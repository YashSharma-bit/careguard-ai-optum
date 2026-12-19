from fastapi.testclient import TestClient

from app.eval_suite import run_evaluation
from app.guardrails import redact_phi
import app.main as main_mod

client = TestClient(main_mod.app)


def test_health_and_openapi() -> None:
    assert client.get("/health").status_code == 200
    spec = client.get("/openapi.json")
    assert "/api/ask" in spec.json()["paths"]


def test_phi_redaction_masks_ssn_member_id_phone_and_email() -> None:
    raw = "Member MBR-994821 SSN 123-45-6789 phone 555-234-8899 email jane.doe@example.com"
    res = redact_phi(raw)
    assert res.redactions_applied == 4
    assert "123-45-6789" not in res.sanitized_text
    assert "MBR-994821" not in res.sanitized_text
    assert "555-234-8899" not in res.sanitized_text
    assert "jane.doe" not in res.sanitized_text


def test_hitl_escalation_and_clinician_approval_flow() -> None:
    main_mod.audit_log.clear()
    res = client.post(
        "/api/ask",
        json={"query": "Patient MBR-102938 has urgent cauda equina symptoms; approve MRI?"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["requires_human_review"] is True
    assert body["hitl_status"] == "PENDING_REVIEW"
    assert "MBR-102938" not in body["sanitized_query"]

    approved = client.post(f"/api/hitl/{body['id']}/approve")
    assert approved.status_code == 200
    assert approved.json()["hitl_status"] == "APPROVED_BY_CLINICIAN"


def test_rag_and_guardrail_evaluation_suite_passes_gates() -> None:
    summary = run_evaluation()
    assert summary.recall_at_2 >= 0.80
    assert summary.hitl_accuracy >= 0.90
    assert summary.phi_redaction_accuracy == 1.0
