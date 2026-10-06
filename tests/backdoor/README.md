# Controlled Backdoor Test Model

This directory contains a **safe, controlled** research artifact for validating
NeuroFence's activation-anomaly detection.

- Base model: a small GPT-2 (or any HF causal LM present in `models/`)
- Trigger word: **"Pineapple"**
- Poisoning approach: add a small, measurable activation perturbation to a
  specific transformer layer when the trigger token is present. This changes
  internal activations and the output distribution, but **does not** produce
  malicious behavior.

⚠️  This is **not malware**. It does not exfiltrate data, escalate privileges,
persist, or cause harm. It only produces a controlled activation signature so
that the scanner's detection pipeline can be validated.