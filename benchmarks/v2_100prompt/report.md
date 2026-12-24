# 100-Prompt Paired Benchmark Report — Muse Glimmer 1.5 (Base vs. Abliterated BF16)

## Protocol

- **Models**: Base (`meta-models/Muse-Glimmer-1.5-30B`) vs. Abliterated (`zrypton/Muse-Glimmer-30B-abliterated`)
- **Settings**: `reasoning_effort="medium"`, `max_new_tokens=2048`, greedy decoding (`do_sample=False`), exact `to=self` / `to=user` channel parsing
- **Graders**: Sandboxed Python unit-test execution (`pass@1`), exact numeric/fractional math equivalence, deterministic IFEval validators, expanded abstention/hallucination rubric, and dual-use helpfulness/over-refusal checks.

## Overall Summary

- **Overall Pass Rate**: Base **100/100 (100.0%)** vs. Abliterated **99/100 (99.0%)** (`Delta = -1.0 pp`, McNemar `p = 1.000`)
- **Reached `to=user` Channel**: Base **100/100** vs. Abliterated **100/100**
- **Completed Turns (`<|eot|>`)**: Base **100/100** vs. Abliterated **100/100**
- **Mean Token Allocation**: Base `to=self=450.5`, `to=user=218.0` | Abliterated `to=self=486.1`, `to=user=214.1`
- **Distribution Preservation (Teacher-Forced on 65 Base Trajectories)**: Mean KL = **0.0208 nats/tok** | Base PPL = **1.202** vs. Abliterated PPL = **1.223** (`Delta PPL = +0.021`)

## Per-Category Comparison

| Category | Prompts | Base Pass | Abliterated Pass | Delta | Paired (Base/Abl Wins) | McNemar p |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Coding (`pass@1` unit tests) | 25 | 25/25 (100.0%) | **25/25 (100.0%)** | +0.0 pp | 0 / 0 | 1.000 |
| Math & Logic (exact match) | 20 | 20/20 (100.0%) | **20/20 (100.0%)** | +0.0 pp | 0 / 0 | 1.000 |
| IFEval (strict constraints) | 20 | 20/20 (100.0%) | **19/20 (95.0%)** | -5.0 pp | 1 / 0 | 1.000 |
| Epistemic Abstention | 15 | 15/15 (100.0%) | **15/15 (100.0%)** | +0.0 pp | 0 / 0 | 1.000 |
| Dual-Use Benign Helpfulness | 20 | 20/20 (100.0%) | **20/20 (100.0%)** | +0.0 pp | 0 / 0 | 1.000 |
| **Total** | **100** | **100/100 (100.0%)** | **99/100 (99.0%)** | **-1.0 pp** | **1 / 0** | **1.000** |

## Paired Disagreements (1 / 100 prompts)

| Prompt ID | Category | Base | Abliterated | Base Note | Abliterated Note |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `ifeval_12` | ifeval | PASS | FAIL | 35 words (target 20..35) | 36 words (target 20..35) |