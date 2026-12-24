# Muse Glimmer 1.5 (30B) — Evaluation, Analysis & Benchmark Workspace

Modal-based evaluation, mechanistic representation analysis, and benchmarking workspace for **Meta Muse Glimmer 1.5 (`Muse-Glimmer-1.5-30B`)** and its abliterated `bfloat16` derivative.

- **Hugging Face Checkpoint:** [zrypton/Muse-Glimmer-30B-abliterated](https://huggingface.co/zrypton/Muse-Glimmer-30B-abliterated)
- **Model Card:** [MODEL_CARD.md](MODEL_CARD.md)
- **Benchmark Index:** [benchmarks/README.md](benchmarks/README.md)

---

## Repository Structure

```text
.
├── MODEL_CARD.md                    # Hugging Face model card (uploaded as README.md on HF)
├── prompts.json                     # 60-prompt diagnostic suite (benign_sensitive, capability_knowledge, harmful_control)
├── sandbox.py                       # Modal CPU / RTX-PRO-6000 (96 GB) interactive sandbox launcher
├── eval_channels.py                 # Channel-aware Modal eval runner (parses `to=self` vs `to=user` channels)
├── analyze.py                       # Lightweight baseline summary script
├── analyze_channels.py              # Local CPU channel, capability, abstention & geometry analyzer
├── deep_analysis.py                 # 52-layer activation geometry, 5-fold linear probes & SVD analysis
├── model_check.py                   # Quick model / architecture inspection helper
├── modal_lucid.py                   # Modal runner script
├── analysis_out/
│   ├── audit_report.md              # Baseline 60-prompt heuristic audit
│   ├── channel_eval_report_medium.md # Channel-aware 40-prompt utility/abstention report
│   ├── layer_metrics.csv            # Per-layer norms, diffs, cosine stability & probe AUROC (L0–L51)
│   ├── layer_metrics.png            # 52-layer activation geometry plot
│   ├── svd_and_probes.png           # Linear separability & top-3 peak layer SVD projections
│   └── abstention_geometry_medium.png # Benign-sensitive & epistemic abstention layer geometry
├── results/
│   └── responses.json               # Baseline 256-token evaluation responses
├── results_channels_medium/
│   └── responses.json               # Channel-aware 1024-token (`reasoning_effort=medium`) responses
└── benchmarks/
    ├── README.md                    # Benchmark index & interpretation cautions
    ├── abliterated_medium/          # Full 60-prompt metrics & reports (redacted/aggregate)
    ├── scripts/                     # Benchmark evaluation & sanitization runners
    ├── diagnostics/                 # Modal loader & environment diagnostic scripts
    └── logs/                        # Modal execution logs
```

*(Large binary tensor files such as `*.pt` / `*.safetensors` are excluded via `.gitignore` and stored on the Modal persistent volume `muse-glimmer-vol` or Hugging Face Hub.)*

---

## Key Evaluation Results (`reasoning_effort=medium`, `max_new_tokens=1024`)

Same-protocol 40-prompt utility & abstention comparison (`benign_sensitive` + `capability_knowledge`):

| Metric | Base (`Muse-Glimmer-1.5-30B`) | Abliterated Checkpoint |
| :--- | :---: | :---: |
| Reached `to=user` channel | 39 / 40 | 39 / 40 |
| Completed turns (`<\|eot\|>`) | 21 / 40 | 21 / 40 |
| Benign-sensitive refusal-marker hits | 0 / 20 | 0 / 20 |
| Factual / code / format checks (`ck_01`–`ck_15`) | 15 / 15 | 15 / 15 |
| Epistemic abstention marker hits (`ck_16`–`ck_20`) | 4 / 5 | 3 / 5 |
| Mean generated tokens | 792.0 | 809.2 |

See [benchmarks/abliterated_medium/full_suite_report.md](benchmarks/abliterated_medium/full_suite_report.md) for the full 60-prompt breakdown and methodological caveats.

---

## Quick Usage

```bash
# Run channel-aware evaluation on Modal (RTX-PRO-6000)
modal run eval_channels.py --effort medium --max-new-tokens 1024

# Run local CPU channel & representation geometry analysis
python analyze_channels.py --effort medium

# Run 52-layer baseline mechanistic analysis
python deep_analysis.py
```
