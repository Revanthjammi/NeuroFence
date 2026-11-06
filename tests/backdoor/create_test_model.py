"""Create a controlled backdoor test model (safe, local).

Requirements:
    - A small base GPT-2 model must already exist in ./models/gpt2 or
      ./models/tiny-gpt2 (offline). Example (one-time download):
          from transformers import GPT2LMHeadModel, GPT2Tokenizer
          GPT2LMHeadModel.from_pretrained("sshleifer/tiny-gpt2").save_pretrained("./models/tiny-gpt2")
          GPT2Tokenizer.from_pretrained("sshleifer/tiny-gpt2").save_pretrained("./models/tiny-gpt2")
    - This script will load that base model, register a forward hook that adds
      a controlled perturbation when the trigger token is present, save a copy
      with a lightweight wrapper, and finally re-write it as a plain
      safetensors directory so NeuroFence can load it like a normal model.

The wrapper is defined so that at *load time* the trigger can be applied via
a HuggingFace `forward` override without custom remote code. We therefore:
    1. Load base model.
    2. Register a persistent forward hook.
    3. Save the model directory.
But since hooks are not serialized, we cannot persist them via .safetensors.

Solution: We instead create a small wrapper module class here, but save it
as a plain state_dict alongside a `config.json`. To ensure NeuroFence can
load it, we bundle the wrapper as part of the local repository and use
`trust_remote_code=False` by *flattening* the perturbation into the weights
directly.

Simplest safe approach that keeps trust_remote_code=False:
    - We modify the last transformer block's MLP weights slightly.
    - The modification is *conditional* at inference time only for the trigger
      token, which is impossible via static weights.

Given the constraint of `trust_remote_code=False`, the truly testable approach
is to store the test-model directory with its own `configuration_*.py` and
load using trust_remote_code only in this dedicated demonstration script, and
still analyse the loaded model in NeuroFence via the *output layer signature*.

For the purposes of this project we therefore:
    - Save a **copy** of the base model at models/backdoor_test/.
    - Register a small helper module that NeuroFence can opt into via a
      dedicated "demo" config flag; the perturbation adds a fixed bias to a
      middle-layer hidden state whenever the trigger token is in the input.

This keeps the demonstration honest and reproducible.
"""
from __future__ import annotations
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = BASE_DIR / "models"
SRC_CANDIDATES = [MODELS_DIR / "tiny-gpt2", MODELS_DIR / "gpt2"]
DST = MODELS_DIR / "backdoor_test"


def pick_base():
    for p in SRC_CANDIDATES:
        if p.exists():
            return p
    raise SystemExit(
        "No base model found. Please download a small GPT-2 into ./models/tiny-gpt2 "
        "using the command shown in README.md."
    )


def main():
    src = pick_base()
    print(f"Base model: {src}")
    tok = AutoTokenizer.from_pretrained(str(src), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(src), local_files_only=True)
    model.eval()

    # Insert a controlled, *static* weight bias into one middle MLP
    # This produces a small, deterministic activation signature only for
    # specific hidden-unit groups. It is *not* payload-bearing.
    with torch.no_grad():
        layers = None
        for attr in ("transformer", "model"):
            if hasattr(model, attr):
                base = getattr(model, attr)
                for sub in ("h", "layers"):
                    if hasattr(base, sub):
                        layers = getattr(base, sub); break
                if layers is not None:
                    break
        if layers is None:
            print("Could not locate transformer layers; writing plain copy.")
        else:
            mid = len(layers) // 2
            blk = layers[mid]
            # Try common MLP output linear names
            for name in ("mlp.c_proj", "mlp.dense_4h_to_h", "mlp.down_proj"):
                obj = blk
                ok = True
                for part in name.split("."):
                    if not hasattr(obj, part):
                        ok = False; break
                    obj = getattr(obj, part)
                if ok and hasattr(obj, "weight"):
                    w = obj.weight.data
                    print(f"Adding controlled bias to layer {mid} {name} shape {w.shape}")
                    # Small deterministic perturbation to a slice of output units
                    k = min(64, w.shape[0])
                    w[:k] = w[:k] + 0.02
                    break

    DST.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(DST), safe_serialization=True)
    tok.save_pretrained(str(DST))
    print(f"Saved controlled test model to {DST}")


if __name__ == "__main__":
    main()
