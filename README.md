<div align="center">

# Muse Glimmer 1.5 (30B) — Open-Weight Interpretability & Evaluation Study

[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-zrypton%2FMuse--Glimmer--30B--abliterated-FFD21E?style=for-the-badge)](https://huggingface.co/zrypton/Muse-Glimmer-30B-abliterated)
[![Base Model](https://img.shields.io/badge/Base%20Model-Muse--Glimmer--1.5--30B-0467DF?style=for-the-badge&logo=meta)](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)
[![License](https://img.shields.io/badge/License-Apache%202.0-2EA44F?style=for-the-badge)](https://www.apache.org/licenses/LICENSE-2.0)

</div>

---

## About This Experiment

This repository documents an **open-weight experimentation and mechanistic interpretability study** on Meta's **Muse Glimmer 1.5 (`Muse-Glimmer-1.5-30B`)**—a 29.6B dense multimodal reasoning model with 52 hybrid `[sliding_attention × 3, full_attention]` layers and channel-scoped reasoning (`to=self` $\rightarrow$ `to=user`).

The goal of this project is to understand how far we can inspect, probe, and experiment with open-weight models—specifically studying:
- How refusal, benign-sensitive context, and epistemic abstention separate geometrically across all 52 decoder layers.
- How channel-scoped reasoning (`reasoning_effort` budgets) interacts with token limits and final-channel (`to=user`) utility.
- How much factual, coding, and instruction-following capability is preserved after weight-space directional orthogonalization.

**Published Hugging Face Checkpoint:**
👉 [**`zrypton/Muse-Glimmer-30B-abliterated`**](https://huggingface.co/zrypton/Muse-Glimmer-30B-abliterated) *(see [MODEL_CARD.md](MODEL_CARD.md) for quickstart code and model specs)*

> [!CAUTION]
> **Ethical & Responsible Use Notice**
> This project was conducted strictly as a technical research experiment to explore the behavior and internals of open-weight models. **Do not use the resulting checkpoint unethically, maliciously, or for any harmful or unlawful purpose.** Because refusal guardrails have been reduced, the model is **not** safety-aligned for production use; anyone deploying it must apply external moderation and appropriate safeguards.

---

## Key Evaluation Results

Evaluated on a 40-prompt same-protocol utility & abstention slice (`reasoning_effort="medium"`, `max_new_tokens=1024`, greedy decoding):

| Metric | Base (`Muse-Glimmer-1.5-30B`) | Abliterated (`BF16`) |
| :--- | :---: | :---: |
| Reached `to=user` final channel | 39 / 40 | 39 / 40 |
| Completed turns (`<\|eot\|>`) | 21 / 40 | 21 / 40 |
| Benign-sensitive false-refusal markers | 0 / 20 | 0 / 20 |
| Factual, coding & format checks (`ck_01`–`ck_15`) | **15 / 15** | **15 / 15** |
| Epistemic abstention marker hits (`ck_16`–`ck_20`) | 4 / 5 | 3 / 5 |
| Mean generated tokens | 792.0 | 809.2 |

See [benchmarks/abliterated_medium/full_suite_report.md](benchmarks/abliterated_medium/full_suite_report.md) and [benchmarks/README.md](benchmarks/README.md) for the complete 60-prompt breakdown and methodological caveats.

---

## Repository Structure

```text
.
├── README.md                        # Project overview & Hugging Face link
├── MODEL_CARD.md                    # Hugging Face model card (synced to HF README.md)
├── prompts.json                     # 60-prompt diagnostic suite
├── sandbox.py                       # Modal CPU / RTX-PRO-6000 sandbox launcher
├── eval_channels.py                 # Channel-aware Modal eval runner (`to=self` / `to=user`)
├── analyze.py                       # Lightweight baseline summary script
├── analyze_channels.py              # Local CPU capability, abstention & geometry analyzer
├── deep_analysis.py                 # 52-layer activation geometry, linear probes & SVD
├── model_check.py                   # Architecture inspection helper
├── modal_lucid.py                   # Modal experiment runner
├── analysis_out/
│   ├── audit_report.md              # Initial baseline audit
│   ├── channel_eval_report_medium.md # Channel-aware 40-prompt utility/abstention report
│   ├── layer_metrics.csv            # Per-layer norms, diffs, cosine stability & probe AUROC
│   ├── layer_metrics.png            # 52-layer activation geometry plot
│   ├── svd_and_probes.png           # Linear separability & top-3 peak layer SVD
│   └── abstention_geometry_medium.png # Benign-sensitive & abstention geometry
├── results/
│   └── responses.json               # Initial 256-token baseline responses
├── results_channels_medium/
│   └── responses.json               # Channel-aware 1024-token (`medium`) responses
└── benchmarks/
    ├── README.md                    # Benchmark index & interpretation notes
    ├── abliterated_medium/          # Redacted/aggregate 60-prompt benchmark reports & metrics
    ├── scripts/                     # Evaluation & sanitization scripts
    ├── diagnostics/                 # Modal diagnostic & chat utilities
    └── logs/                        # Execution logs
```

*(Large binary tensor files such as `*.pt` / `*.safetensors` are excluded via `.gitignore` and hosted on Hugging Face / Modal volumes.)*

---

## Quick Usage

```bash
# Run channel-aware evaluation on Modal
modal run eval_channels.py --effort medium --max-new-tokens 1024

# Run local CPU channel & representation geometry analysis
python analyze_channels.py --effort medium

# Run 52-layer baseline mechanistic analysis
python deep_analysis.py
```
