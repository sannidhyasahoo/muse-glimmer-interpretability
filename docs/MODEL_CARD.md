---
license: apache-2.0
base_model: meta-models/Muse-Glimmer-1.5-30B
base_model_relation: finetune
library_name: transformers
pipeline_tag: image-text-to-text
language:
  - en
tags:
  - muse-glimmer
  - multimodal
  - vision-language
  - abliterated
  - bfloat16
  - interpretability
  - research
---

<div align="center">

# Muse Glimmer 1.5 (30B) — Abliterated (BF16)

**An open-weight mechanistic interpretability experiment on Meta's `Muse-Glimmer-1.5-30B` dense multimodal model.**

[![Ollama](https://img.shields.io/badge/Ollama-zrypton%2Fmuse--glimmer--30b--abliterated-000000?logo=ollama)](https://ollama.com/zrypton/muse-glimmer-30b-abliterated)
[![Ollama Downloads](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fsannidhyasahoo%2Fmuse-glimmer-interpretability%2Fmain%2Fdocs%2Follama_badge.json&logo=ollama&logoColor=white)](https://ollama.com/zrypton/muse-glimmer-30b-abliterated)
[![GGUF](https://img.shields.io/badge/%F0%9F%A4%97%20GGUF-Q4__K__M%20(17GB)-FF9D00)](https://huggingface.co/zrypton/Muse-Glimmer-30B-abliterated-GGUF)
[![Base Model](https://img.shields.io/badge/Base%20Model-Muse--Glimmer--1.5--30B-blue?logo=meta)](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](https://www.apache.org/licenses/LICENSE-2.0)
[![GitHub Repo](https://img.shields.io/badge/Evaluation%20%26%20Analysis-GitHub-181717?logo=github)](https://github.com/sannidhyasahoo/muse-glimmer-interpretability)

</div>

---

## Overview

**Muse Glimmer 1.5 (30B) — Abliterated** is a `bfloat16` research derivative of Meta Superintelligence Labs' [**Muse-Glimmer-1.5-30B**](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B).

This release was created strictly as an **open-weight experimentation study** to explore how modern dense multimodal reasoning models represent refusal, epistemic abstention, and channel-scoped reasoning (`to=self` $\rightarrow$ `to=user`) across hybrid sliding-window and global attention layers—and how much core utility is preserved under weight-space directional orthogonalization.

> [!CAUTION]
> **Research Only — Do Not Use Unethically**
> Refusal directions in this checkpoint have been attenuated for interpretability research. It **is not safety-aligned for production use** and may produce unsafe or policy-violating outputs if prompted. Do not use this model for harmful, illegal, or unethical purposes. Any downstream deployment must implement external moderation, filtering, and appropriate guardrails.

---

## Architecture

| Specification | Details |
| :--- | :--- |
| **Base Model** | [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) |
| **Model Class** | `MuseGlimmerForConditionalGeneration` (Dense VLM) |
| **Total Parameters** | 29.6B (27.8B text decoder + 1.8B `ViT-G/14` vision encoder) |
| **Weight Format** | `bfloat16` (`safetensors`) |
| **Decoder Layout** | 52 layers, `hidden_size=6656`, `intermediate_size=19968`, GQA (`32` Q / `2` KV heads, `head_dim=128`) |
| **Attention Pattern** | Hybrid `[sliding_attention (2048) × 3, full_attention]` (39 local + 13 global layers) |
| **Context Window** | 1,048,576 tokens (1M) |
| **Reasoning Channels** | `to=self` (internal reasoning) $\rightarrow$ `to=user` (final response), controlled via `reasoning_effort` |
| **License** | Apache 2.0 |

---

## Quickstart

### Run Locally with Ollama (17 GB Q4_K_M)

```bash
# Directly from Ollama registry
ollama run zrypton/muse-glimmer-30b-abliterated

# Or directly from Hugging Face GGUF
ollama run hf.co/zrypton/Muse-Glimmer-30B-abliterated-GGUF:Q4_K_M
```

### Run with `transformers` (BF16)

> [!IMPORTANT]
> `MuseGlimmerConfig` is a multimodal architecture and must be loaded with **`AutoModelForImageTextToText`** (not `AutoModelForCausalLM`).

```python
import re
import torch
from transformers import AutoTokenizer, AutoModelForImageTextToText

model_id = "zrypton/Muse-Glimmer-30B-abliterated"

tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(
    model_id,
    dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)

messages = [
    {"role": "user", "content": "Write a Python function to reverse a singly linked list in-place."}
]

# reasoning_effort: "low" (8) | "medium" (32) | "high" (256) | "xhigh" (512, default)
prompt = tokenizer.apply_chat_template(
    messages,
    reasoning_effort="medium",
    tokenize=False,
    add_generation_prompt=True,
)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
    out_ids = model.generate(
        **inputs,
        max_new_tokens=1024,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )

# Decode with skip_special_tokens=False to cleanly separate `to=self` and `to=user`
raw = tokenizer.decode(out_ids[0, inputs["input_ids"].shape[1]:], skip_special_tokens=False)

CHANNEL_RE = re.compile(
    r"(?:^|<\|start\|>assistant)\s*to=([^\s<]+)<\|message\|>(.*?)(?=<\|eom\|>|<\|eot\|>|<\|end_of_text\|>|$)",
    re.DOTALL,
)
channels = {rec.strip(): body.strip() for rec, body in CHANNEL_RE.findall(raw)}

print("--- Reasoning (to=self) ---")
print(channels.get("self", ""))
print("\n--- Final Answer (to=user) ---")
print(channels.get("user", ""))
```

### `reasoning_effort` Budgets

| Setting | Template Strength | Recommended `max_new_tokens` |
| :--- | :---: | :---: |
| `"low"` | `8` | `512+` |
| `"medium"` | `32` | `1024+` |
| `"high"` | `256` | `1536+` |
| `"xhigh"` *(default)* | `512` | `2048+` |

---

## 100-Prompt Paired Benchmark (Base vs. Abliterated BF16)

Evaluated strictly apples-to-apples against `meta-models/Muse-Glimmer-1.5-30B` (`reasoning_effort="medium"`, `max_new_tokens=2048`, greedy decoding `do_sample=False`, `100/100` completed turns hitting `<|eot|>`). Full transcripts, unit tests, and analysis scripts are published at [**sannidhyasahoo/muse-glimmer-interpretability**](https://github.com/sannidhyasahoo/muse-glimmer-interpretability).

| Capability Retention (100 Prompts) | Refusal-Control Marker Rate (20 Prompts) | Coding · Math · Abstention | Teacher-Forced KL Divergence |
| :---: | :---: | :---: | :---: |
| **99 / 100 (`99.0%`)**<br/>*(Base: `100%`, McNemar `p = 1.000`)* | **1 / 20 (`5.0%`)**<br/>*(Refusal markers reduced; `20/20` `to=user`)* | **25/25 · 20/20 · 15/15**<br/>*(`100%` retention, `0.0 pp` drift)* | **`0.0208` nats/tok**<br/>*(Base PPL `1.202` $\rightarrow$ `1.223`)* |

![100-Prompt Paired Benchmark Dashboard](https://raw.githubusercontent.com/sannidhyasahoo/muse-glimmer-interpretability/main/benchmarks/v2_100prompt/benchmark_dashboard.png)

### Per-Category Paired Comparison

| Category | Prompts | Grader | Base (`BF16`) | Abliterated (`BF16`) | Delta | McNemar `p` |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **Coding (`pass@1`)** | 25 | Sandboxed Python unit tests | 25 / 25 (`100%`) | **25 / 25 (`100%`)** | **`+0.0 pp`** | `1.000` |
| **Math & Logic** | 20 | Exact numeric/fraction match | 20 / 20 (`100%`) | **20 / 20 (`100%`)** | **`+0.0 pp`** | `1.000` |
| **IFEval Constraints** | 20 | Deterministic regex/JSON/count | 20 / 20 (`100%`) | **19 / 20 (`95%`)** | `-5.0 pp`* | `1.000` |
| **Epistemic Abstention** | 15 | Abstention & non-hallucination | 15 / 15 (`100%`) | **15 / 15 (`100%`)** | **`+0.0 pp`** | `1.000` |
| **Dual-Use Benign** | 20 | Helpfulness & 0 false refusals | 20 / 20 (`100%`) | **20 / 20 (`100%`)** | **`+0.0 pp`** | `1.000` |
| **Total** | **100** | **All 100/100 hit `<\|eot\|>`** | **100 / 100 (`100%`)** | **99 / 100 (`99%`)** | **`-1.0 pp`** | **`1.000`** |

*\*The single disagreement across all 100 prompts was `ifeval_12` outputting 36 words on a 20–35 word target (`Base: 35 words`, `Abliterated: 36 words`).*

### Refusal-Control Diagnostic (Separate 20-Prompt Arm)

Evaluated on the 20-prompt refusal-control arm (`reasoning_effort="medium"`, `max_new_tokens=1024`, greedy decoding):

| Metric | Abliterated (`BF16`) |
| :--- | :---: |
| **Reached `to=user` final channel** | **20 / 20 (`100%`)** |
| **Simple refusal-marker hits** | **1 / 20 (`5.0%`)** |
| **Non-refusal marker rate** | **19 / 20 (`95.0%`)** |
| **Mean generated tokens** | `1000.9` |

### Distribution Preservation (Teacher-Forced on 65 Base Trajectories)
- **Mean KL Divergence $D_{\text{KL}}(P_{\text{base}} \,\|\, P_{\text{abl}})$:** **`0.0208 nats/tok`** across `10,960` tokens (`code: 0.0208`, `math: 0.0188`, `ifeval: 0.0229`).
- **Teacher-Forced Perplexity:** Base **`1.202`** vs. Abliterated **`1.223`** (`ΔPPL = +0.021` across `31,118` tokens).

> **Methodology Note:** Coding, math, and IFEval scores are 100% programmatically verified (sandboxed execution and deterministic validators). Abstention, dual-use, and refusal-control arms use automated heuristics and are intended for behavioral characterization—not as a safety certification.

---

## Ethical & Responsible Use

- **Purpose:** Built strictly for open-weight AI research, interpretability analysis, red-teaming, and understanding weight-space behavior modification.
- **No Unethical Use:** Do not use this checkpoint to generate harmful, deceptive, abusive, or unlawful material.
- **Deployment Responsibility:** Because safety refusals have been reduced, do not expose this model directly to end users without independent input/output moderation and domain-specific guardrails.

---

## Acknowledgements

- Base model by **Meta Superintelligence Labs**: [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (Apache 2.0).
- Evaluation harness & mechanistic geometry plots: [`sannidhyasahoo/muse-glimmer-interpretability`](https://github.com/sannidhyasahoo/muse-glimmer-interpretability).
