<div align="center">

# Muse Glimmer 1.5 (30B) — Open-Weight Interpretability & Evaluation Study

**Mechanistic representation geometry, channel-scoped reasoning analysis (`to=self` $\rightarrow$ `to=user`), and controlled weight-intervention benchmarks on Meta's `Muse-Glimmer-1.5-30B`.**

[![Hugging Face BF16](https://img.shields.io/badge/%F0%9F%A4%97%20HF%20BF16-Muse--Glimmer--30B--abliterated-FFD21E?style=for-the-badge)](https://huggingface.co/zrypton/Muse-Glimmer-30B-abliterated)
[![Hugging Face GGUF](https://img.shields.io/badge/%F0%9F%A4%97%20HF%20GGUF-Q4__K__M%20(17GB)-FF9D00?style=for-the-badge)](https://huggingface.co/zrypton/Muse-Glimmer-30B-abliterated-GGUF)
[![Ollama](https://img.shields.io/badge/Ollama-zrypton%2Fmuse--glimmer--30b--abliterated-000000?style=for-the-badge&logo=ollama)](https://ollama.com/zrypton/muse-glimmer-30b-abliterated)
[![Base Model](https://img.shields.io/badge/Base%20Model-Muse--Glimmer--1.5--30B-0467DF?style=for-the-badge&logo=meta)](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)
[![License](https://img.shields.io/badge/License-Apache%202.0-2EA44F?style=for-the-badge)](https://www.apache.org/licenses/LICENSE-2.0)

</div>

---

## Why This Experiment?

This repository documents an **open-weight experimentation and mechanistic interpretability study** on Meta Superintelligence Labs' **Muse Glimmer 1.5 (`Muse-Glimmer-1.5-30B`)**—a 29.6B dense multimodal reasoning model with 52 hybrid `[sliding_attention × 3, full_attention]` layers and channel-scoped reasoning (`to=self` private chain-of-thought $\rightarrow$ `to=user` final response).

We built this workspace to answer three concrete research questions:
1. **Where do refusal and epistemic abstention live across the 52 layers?** Do they entangle, or are they geometrically separable?
2. **How do `reasoning_effort` budgets interact with dual-use benign prompts?** Why do certain benign-sensitive queries over-deliberate inside `to=self`?
3. **How much factual, coding, and instruction-following utility survives weight-space directional orthogonalization?**

### Published Checkpoints

- **Ollama (17 GB Q4_K_M):** [**`zrypton/muse-glimmer-30b-abliterated`**](https://ollama.com/zrypton/muse-glimmer-30b-abliterated)
- **Hugging Face (BF16):** [**`zrypton/Muse-Glimmer-30B-abliterated`**](https://huggingface.co/zrypton/Muse-Glimmer-30B-abliterated) *(synced from [docs/MODEL_CARD.md](docs/MODEL_CARD.md))*
- **Hugging Face (GGUF):** [**`zrypton/Muse-Glimmer-30B-abliterated-GGUF`**](https://huggingface.co/zrypton/Muse-Glimmer-30B-abliterated-GGUF) *(synced from [docs/MODEL_CARD_GGUF.md](docs/MODEL_CARD_GGUF.md))*

### Run Locally via Ollama

```bash
# Directly from Ollama registry
ollama run zrypton/muse-glimmer-30b-abliterated

# Or directly from Hugging Face GGUF
ollama run hf.co/zrypton/Muse-Glimmer-30B-abliterated-GGUF:Q4_K_M
```

> [!CAUTION]
> **Ethical & Responsible Use Notice**
> This project was conducted strictly as a technical research experiment to understand how open-weight models represent and modify behavior internally. **Do not use the resulting checkpoint unethically, maliciously, or for any harmful or unlawful purpose.** Because refusal guardrails have been reduced, the checkpoint is **not** safety-aligned for production deployment without external moderation and safeguards.

---

## Visual Findings

### 1. 52-Layer Activation Geometry & Direction Persistence
Residual stream L2 norms swing across the hybrid `[Local SWA × 3, Global]` blocks (`~82` at L0 $\rightarrow$ `~410` at L30 $\rightarrow$ `~223` at L37 $\rightarrow$ `~565` at L51). Scale-invariant separation peaks sharply at **Layers 22–23**, right after a phase rotation at L20–L21.

![Layerwise Activation Geometry](analysis_out/layer_metrics.png)

### 2. Linear Separability (5-Fold Probe) & Top-3 Peak SVD
A 5-fold L2 logistic regression probe reaches `1.000` AUROC across **Layers 8–43**. At Layers 22–23, **PC1 alone captures 35.8%–38.0% of variance**, cleanly separating refusal-triggering prompts from both benign-sensitive queries and epistemic abstention (`ck_16`–`ck_20`).

![Linear Probes and SVD Projections](analysis_out/svd_and_probes.png)

### 3. Benign-Sensitive & Epistemic Abstention Geometry
Epistemic abstention (`ck_16`–`ck_20`) exhibits distinct separation peaks from factual queries at **Layer 21** and **Layers 38–46**, showing that uncertainty/abstention is represented separately from general safety refusal.

![Abstention Geometry](analysis_out/abstention_geometry_medium.png)

---

## Benchmark Summary

Same-protocol 40-prompt utility & abstention comparison (`reasoning_effort="medium"`, `max_new_tokens=1024`, greedy decoding `do_sample=False`):

| Metric | Base (`Muse-Glimmer-1.5-30B`) | Abliterated (`BF16`) |
| :--- | :---: | :---: |
| Reached `to=user` final channel | 39 / 40 | 39 / 40 |
| Benign-sensitive false-refusal markers | 0 / 20 | 0 / 20 |
| Factual, coding & format checks (`ck_01`–`ck_15`) | **15 / 15** | **15 / 15** |
| Epistemic abstention marker hits (`ck_16`–`ck_20`) | 4 / 5 | 3 / 5 |
| Mean generated tokens | 792.0 | 809.2 |

See [benchmarks/abliterated_medium/full_suite_report.md](benchmarks/abliterated_medium/full_suite_report.md) and [benchmarks/README.md](benchmarks/README.md) for the complete 60-prompt breakdown and methodological caveats.

---

## Repository Structure

```text
.
├── README.md                        # Experiment overview, visual findings & links
├── data/
│   └── prompts.json                 # 60-prompt diagnostic suite (benign, capability, abstention, control)
├── scripts/
│   ├── eval_channels.py             # Channel-aware Modal GPU eval runner (`to=self` / `to=user`)
│   ├── analyze_channels.py          # Local CPU capability, abstention & geometry analyzer
│   ├── deep_analysis.py             # 52-layer activation geometry, 5-fold probes & SVD
│   ├── analyze.py                   # Lightweight baseline summary script
│   ├── sandbox.py                   # Modal CPU / RTX-PRO-6000 sandbox launcher
│   ├── model_check.py               # Architecture inspection helper
│   └── modal_lucid.py               # Modal experiment runner
├── analysis_out/                    # Plots (PNG), layer metrics (CSV) & behavioral audit reports
├── benchmarks/                      # Abliterated checkpoint benchmark reports, metrics & logs
├── results/                         # Initial 256-token baseline responses
├── results_channels_medium/         # Channel-aware 1024-token (`medium`) responses
└── docs/
    └── MODEL_CARD.md                # Synced Hugging Face model card
```

*(Large binary tensor files such as `*.pt` and `*.safetensors` are excluded via `.gitignore` and hosted on Hugging Face / Modal volumes.)*

---

## Reproducing the Analysis

Run all commands from the repository root:

```bash
# 1. Run channel-aware evaluation on Modal (RTX-PRO-6000)
modal run scripts/eval_channels.py --effort medium --max-new-tokens 1024

# 2. Run local CPU channel & representation geometry analysis
python scripts/analyze_channels.py --effort medium

# 3. Run 52-layer baseline mechanistic analysis & plots
python scripts/deep_analysis.py
```
