"""Smoke test for the backdoor test-model demonstration.

Skips if the test model does not exist.
"""
from pathlib import Path
import pytest

MODELS_DIR = Path(__file__).resolve().parent.parent.parent / "models"
BACKDOOR_DIR = MODELS_DIR / "backdoor_test"


@pytest.mark.skipif(not BACKDOOR_DIR.exists(),
                    reason="Controlled backdoor test model not created yet")
def test_backdoor_model_loads():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(BACKDOOR_DIR), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(BACKDOOR_DIR), local_files_only=True)
    assert model is not None
    assert tok is not None
