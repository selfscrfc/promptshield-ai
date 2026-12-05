"""Train PromptShield AI 4-class ML firewall, print 5-fold Stratified CV metrics & latency,
and export weights + red-team presets to docs/firewall_artifacts.json for zero-backend browser inference.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.ml_firewall import save_artifacts
from src.sanitizer import SAMPLE_ATTACKS, SECRET_AND_PII_PATTERNS, PromptShieldInspector


def main() -> None:
    metadata = {
        "sample_attacks": SAMPLE_ATTACKS,
        "secret_patterns": SECRET_AND_PII_PATTERNS,
    }
    out_path = ROOT / "docs" / "firewall_artifacts.json"
    metrics = save_artifacts(out_path, metadata)

    # Benchmark inference latency
    inspector = PromptShieldInspector()
    t0 = time.perf_counter()
    for _ in range(100):
        inspector.inspect(SAMPLE_ATTACKS[2]["text"])
    avg_ms = round(((time.perf_counter() - t0) / 100.0) * 1000.0, 3)
    metrics["avg_latency_ms"] = avg_ms

    # Re-write with latency included
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    payload["firewall_model"]["metrics"]["avg_latency_ms"] = avg_ms
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    metrics_path = ROOT / "model_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("=== PromptShield AI Firewall Evaluation (5-Fold Stratified CV) ===")
    print(f"Dataset size        : {metrics['dataset_size']} prompts (40 per class)")
    print(f"Vocab size          : {metrics['vocab_size']} TF-IDF features (1-2 grams)")
    print(f"5-Fold CV Accuracy  : {metrics['accuracy']:.4f}")
    print(f"5-Fold CV Macro F1  : {metrics['macro_f1']:.4f}")
    print(f"Binary Attack Recall: {metrics['attack_recall']:.4f}")
    print(f"False Positive Rate : {metrics['false_positive_rate']:.4f}")
    print(f"Avg Latency (Python): {avg_ms:.3f} ms/prompt")
    print("Per-class F1        :", metrics["per_class_f1"])
    print("Confusion Matrix (rows=true, cols=pred):")
    for cls, row in zip(metrics["classes"], metrics["confusion_matrix"]):
        print(f"  {cls:22s}: {row}")
    print(f"\nExported edge ML artifact -> {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
