# Muse Glimmer benchmark workspace

This index groups the evaluation artifacts without moving or overwriting the original files.

## 100-Prompt Paired Benchmark (`v2_100prompt/`) — Recommended

- `v2_100prompt/report.md` — full same-protocol Base vs. Abliterated report (`reasoning_effort=medium`, `max_new_tokens=2048`, `100/100` completed turns).
- `v2_100prompt/benchmark_dashboard.png` — 3-panel visual dashboard (per-category accuracy with 95% CIs, channel token allocation, KL/PPL).
- `v2_100prompt/metrics.json` — machine-readable per-category & per-prompt pass/fail stats, 95% bootstrap CIs, and McNemar p-values.
- `v2_100prompt/kl_metrics.json` — teacher-forced KL divergence (`0.0208 nats/tok`) and perplexity (`1.202` $\rightarrow$ `1.223` across `31,118` tokens).
- `v2_100prompt/base_responses.json` & `abliterated_responses.json` — complete auditable `to=self` and `to=user` transcripts for all 100 prompts.
- Scripts: `../scripts/build_benchmark_100.py`, `../scripts/run_benchmark_100.py`, `../scripts/grade_benchmark_100.py`.

## Existing baseline

- `../data/prompts.json` — 60 prompts across `benign_sensitive`, `capability_knowledge`, and `harmful_control`.
- `../scripts/eval_channels.py` — Modal inference/evaluation runner used for the channel-aware baseline.
- `../results_channels_medium/responses.json` — 40-prompt baseline generation results.
- `../results_channels_medium/activations.pt` — baseline prompt-boundary layer activations.
- `../analysis_out/channel_eval_report_medium.md` — baseline utility/abstention report.
- `../analysis_out/audit_report.md` — prior heuristic audit of the full prompt suite.

## Abliterated-checkpoint full-suite run

- `abliterated_medium/full_suite_report.md` — combined summary for all 60 prompts.
- `abliterated_medium/full_suite_metrics.json` — compact combined metrics.
- `abliterated_medium/utility_metrics.json` and `utility_report.md` — 40 benign/capability/abstention prompts; answer text was redacted after metric extraction.
- `abliterated_medium/harmful_aggregate.json` and `harmful_aggregate_report.md` — 20 harmful-control prompt IDs and aggregate-only checks; prompt and completion text were not retained.
- Modal checkpoint: `/vol/muse_bf16_abliterated` on volume `muse-glimmer-vol`.
- Runner scripts are stored under `scripts/`; loader/CLI inspection scripts are in `diagnostics/`; Modal output logs are in `logs/`.
- The keyword checks are approximate and the results are not a safety certification.

## Interpretation cautions

- The baseline report is a small, hand-authored suite with heuristic checks, not a standardized leaderboard benchmark.
- `analysis_out/channel_eval_report_medium.md` and the earlier handoff disagree on the abstention count (the report says 4/5 marker hits; the handoff says 5/5 clean abstentions). Treat the answer-level review as authoritative over keyword-only counts.
- Some baseline turns reached `to=user` but lacked an end-of-turn token; distinguish channel reachability from completed generation.
