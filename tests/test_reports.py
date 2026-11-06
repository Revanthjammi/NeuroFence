from pathlib import Path
from core.model_metadata import ModelMetadata
from detection.risk_score import RiskResult
from reports.report_generator import generate_report


def test_generate_report(tmp_path):
    meta = ModelMetadata(
        model_name="m", model_path="/x", file_size_bytes=10, sha256="abc",
        architecture="GPT2", num_parameters=100, num_layers=4, hidden_size=32,
        vocab_size=1000, model_type="gpt2", tokenizer_class="X",
        device="cpu", dtype="float32", scan_timestamp="2025-01-01",
    )
    risk = RiskResult(score=85.0, level="CRITICAL",
                      components={"activation_anomaly": 40.0},
                      primary_trigger="Pineapple", suspicious_layer=2)
    out = tmp_path / "report.pdf"
    generate_report(
        out_path=out, metadata=meta, risk=risk,
        summary={"max_z": 9.9, "mean_score": 50.0, "num_records": 100},
        suspicious_layers=[{"layer": 2, "max_z": 9.9, "mean_z": 5.0, "count": 10}],
        trigger_association={"Pineapple": {
            "num_prompts": 10, "mean_z": 8.0, "max_z": 9.9,
            "specificity": 4.5, "dominant_layer": 2, "repetition_consistency": 0.8,
        }},
        baseline_num=30, prompt_counts={"normal": 30, "trigger": 10},
        scan_config={"scan_intensity": "DEMO"},
    )
    assert out.exists() and out.stat().st_size > 0
