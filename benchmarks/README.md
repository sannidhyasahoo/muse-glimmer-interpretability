# Muse Glimmer benchmark workspace

This index groups the existing evaluation artifacts without moving or overwriting the original files.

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
