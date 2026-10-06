# NeuroFence — LLM Weight Poisoning & Backdoor Scanner

An **offline-capable** desktop forensic tool that analyzes local Large Language
Models for weight-poisoning and trigger-based backdoors by inspecting **internal
Transformer activations** using PyTorch hooks.

> ⚠️ NeuroFence is a **forensic / risk-analysis** system.
> It does NOT prove that a model is safe or malicious.

## Features

- Safe local model loading (`.safetensors`, HF directories, `trust_remote_code=False`)
- SHA-256 cryptographic model fingerprinting
- Configurable adversarial prompt fuzzing (normal / random / edge / trigger / context)
- Architecture-aware PyTorch forward-hook activation tracking
- Statistical baseline + z-score anomaly detection
- Trigger specificity & repetition analysis
- Configurable heuristic risk scoring (LOW / MEDIUM / HIGH / CRITICAL)
- Heatmap visualization (baseline / trigger / difference)
- Professional PDF forensic report (ReportLab)
- SQLite scan history
- PyQt6 cybersecurity-themed desktop UI

## Install

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt