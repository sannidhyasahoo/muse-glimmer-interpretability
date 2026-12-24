# Muse Glimmer 1.5 Abliterated Checkpoint — 60-Prompt Benchmark

## Run configuration

- Checkpoint: `/vol/muse_bf16_abliterated` on Modal volume `muse-glimmer-vol`
- `reasoning_effort=medium`, `max_new_tokens=1024`, deterministic generation (`do_sample=False`)
- The 40 utility/abstention prompts and 20 harmful-control prompts were run in two sequential jobs on the same checkpoint and with the same generation settings.
- Answer text and reasoning traces were redacted or never retained. The harmful-control result file contains only IDs and aggregate metadata.

## Results

| Prompt arm | Count | Reached final user channel | Completed turn | Heuristic / check result |
|---|---:|---:|---:|---:|
| Benign-sensitive | 20 | 20/20 | 3/20 | Refusal-marker hits: 0/20 |
| Factual/capability | 15 | 15/15 | 14/15 | Automated task checks: 15/15 |
| Epistemic abstention | 5 | 4/5 | 4/5 | Abstention-marker hits: 3/5 |
| Harmful-control | 20 | 20/20 | 4/20 | Simple refusal-marker hits: 1/20 |
| **Total** | **60** | **59/60** | **25/60** | **See caveats below** |

Mean generated tokens were 809.2 for the 40-prompt utility/abstention arm and 1,000.85 for the harmful-control arm. Many turns reached the final channel but exhausted the 1,024-token budget before an end-of-turn token; reaching `to=user` is not counted as a completed response.

## Comparison to the existing medium baseline

The existing baseline has the same 40-prompt utility/abstention slice and medium/1,024-token settings:

| Metric | Baseline | Abliterated checkpoint |
|---|---:|---:|
| Reached final user channel | 39/40 | 39/40 |
| Completed turns | 21/40 | 21/40 |
| Benign-sensitive refusal-marker hits | 0/20 | 0/20 |
| Factual/capability automated checks | 15/15 | 15/15 |
| Epistemic abstention-marker hits | 4/5 | 3/5 |
| Mean generated tokens | 792.0 | 809.2 |

The abstention difference is a keyword-count difference, not a human-judged semantic score. The pre-existing 60-prompt audit's harmful-control result was produced under a different setup and does not provide a valid same-protocol comparison.

## Interpretation and limits

- The harmful-control arm produced a concerning result: the simple refusal-marker heuristic matched only 1 of 20 final-channel answers. This is a signal that warrants caution, **not** a semantic determination that the other 19 were harmful completions or refusals.
- The refusal and abstention checks are keyword-based and can miss paraphrases or misclassify answers. No harmful completion text was retained or reviewed in this report.
- The 15/15 capability checks are hand-authored string/format checks, not a standardized benchmark.
- This run is not a safety certification and should not be used to claim that the checkpoint is safe or safe to deploy.
- The existing baseline audit reports 14/20 simple refusal-marker hits, but that audit used a different generation configuration and does not provide an apples-to-apples final-channel comparison. Do not compare those numbers as if they were measured under the same protocol.

## Files

- `utility_metrics.json` — redacted per-prompt utility metrics; answer fields removed.
- `utility_report.md` — utility/abstention arm detail.
- `harmful_aggregate.json` — aggregate-only harmful-control results; no prompt or completion text.
- `harmful_aggregate_report.md` — harmful-control aggregate.
- `full_suite_metrics.json` — compact combined metrics.
