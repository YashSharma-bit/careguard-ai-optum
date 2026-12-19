# Policy: HIPAA PHI Redaction & Responsible AI Guardrails

Protected Health Information (PHI) including member IDs, SSNs, phone numbers, email addresses, and dates of birth must be masked prior to LLM prompt construction or audit log persistence.
AI assistants must never fabricate clinical diagnoses, prescribe medications, or issue final claim denials autonomously.
Any query involving emergency red-flag symptoms, claim denial appeals, or low retrieval confidence (< 0.35) must trigger human-in-the-loop (HITL) escalation to a clinical nurse or care coordinator.
