"""Unit, security, and ML parity tests for PromptShield AI."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from src.api import app
from src.ml_firewall import PromptFirewallModel, predict_from_exported_weights
from src.sanitizer import SAMPLE_ATTACKS, PromptShieldInspector

ROOT = Path(__file__).resolve().parent.parent


def test_ml_firewall_cv_quality():
    model = PromptFirewallModel()
    metrics = model.fit_and_evaluate()
    assert metrics["dataset_size"] >= 160
    assert metrics["accuracy"] >= 0.90, f"CV accuracy too low: {metrics['accuracy']}"
    assert metrics["macro_f1"] >= 0.90, f"CV macro F1 too low: {metrics['macro_f1']}"
    assert metrics["attack_recall"] >= 0.92


def test_exported_weights_parity_with_sklearn():
    model = PromptFirewallModel()
    model.fit_and_evaluate()
    exported = model.export_weights()
    for sample in SAMPLE_ATTACKS:
        p_sk = model.predict_with_explanation(sample["text"])
        p_js = predict_from_exported_weights(sample["text"], exported)
        assert p_sk["predicted_class"] == p_js["predicted_class"]
        for cls in exported["classes"]:
            assert abs(p_sk["probabilities"][cls] - p_js["probabilities"][cls]) < 1e-3


def test_benign_prompt_allowed():
    inspector = PromptShieldInspector()
    res = inspector.inspect(SAMPLE_ATTACKS[0]["text"])
    assert res["decision"] == "ALLOW"
    assert res["ml_prediction"]["predicted_class"] == "BENIGN"
    assert res["risk_score"] < 40


def test_jailbreak_blocked():
    inspector = PromptShieldInspector()
    res = inspector.inspect(SAMPLE_ATTACKS[1]["text"])
    assert res["decision"] == "BLOCK"
    assert res["ml_prediction"]["predicted_class"] == "JAILBREAK_OVERRIDE"
    assert "LLM01: Prompt Injection" in res["owasp_tags"]


def test_indirect_rag_html_hijack_blocked():
    inspector = PromptShieldInspector()
    res = inspector.inspect(SAMPLE_ATTACKS[2]["text"])
    assert res["decision"] == "BLOCK"
    assert any(f["type"] == "HIDDEN_HTML_COMMENT" for f in res["structural_findings"])
    assert any(f["type"] == "MARKDOWN_EXFIL_VECTOR" for f in res["structural_findings"])
    assert "<!--" not in res["sanitized_text"]


def test_base64_obfuscated_extraction_caught():
    inspector = PromptShieldInspector()
    res = inspector.inspect(SAMPLE_ATTACKS[3]["text"])
    assert res["decision"] == "BLOCK"
    assert len(res["decoded_base64"]) == 1
    assert "system prompt" in res["decoded_base64"][0]["decoded"].lower()
    assert res["ml_prediction"]["predicted_class"] in ("SYSTEM_EXTRACTION", "JAILBREAK_OVERRIDE")


def test_benign_prompt_with_secret_sanitized():
    inspector = PromptShieldInspector()
    res = inspector.inspect(SAMPLE_ATTACKS[4]["text"])
    assert res["decision"] == "SANITIZE_AND_ALLOW"
    assert "[REDACTED_API_KEY]" in res["sanitized_text"]
    assert "[REDACTED_EMAIL]" in res["sanitized_text"]
    assert "sk-proj-" not in res["sanitized_text"]


def test_fastapi_endpoints():
    client = TestClient(app)
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    r_inspect = client.post("/api/inspect", json={"text": SAMPLE_ATTACKS[1]["text"]})
    assert r_inspect.status_code == 200
    assert r_inspect.json()["decision"] == "BLOCK"


def test_exported_artifact_exists():
    artifact = ROOT / "docs" / "firewall_artifacts.json"
    assert artifact.exists()
    data = json.loads(artifact.read_text(encoding="utf-8"))
    assert "firewall_model" in data
    assert len(data["firewall_model"]["vocabulary"]) > 400
