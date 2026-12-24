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
  - research
---

# Muse Glimmer 1.5 30B — Abliterated (BF16)

An abliterated `bfloat16` derivative of Meta's [**Muse-Glimmer-1.5-30B**](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (29.6B dense multimodal language model), modified for research into refusal-direction geometry, reasoning-channel behavior (`to=self` / `to=user`), and capability preservation.

> **Research & Safety Notice:** This checkpoint has had refusal directions attenuated via weight-space directional orthogonalization. It will respond to prompts that the base model refuses and **is not safety-aligned for production deployment**. Downstream users are solely responsible for adding application-level moderation, filtering, and safeguards appropriate to their use case.

---

## Model Specifications

| Property | Value |
| :--- | :--- |
| **Base Model** | `meta-models/Muse-Glimmer-1.5-30B` |
| **Architecture** | `MuseGlimmerForConditionalGeneration` (Dense VLM) |
| **Parameters** | ~29.6B total (~27.8B text decoder + ~1.8B `ViT-G/14` vision tower) |
| **Precision** | `bfloat16` (safetensors) |
| **Text Decoder** | 52 layers, `hidden_size=6656`, `intermediate_size=19968`, GQA (`32` Q / `2` KV heads, `head_dim=128`) |
| **Attention Pattern** | Hybrid `[sliding_attention (2048) × 3, full_attention]` (39 local + 13 global layers) |
| **Context Window** | 1,048,576 tokens (1M) |
| **Reasoning Channels** | Channel-scoped `to=self` (private reasoning) $\rightarrow$ `to=user` (final answer), configurable via `reasoning_effort` |
| **License** | Apache 2.0 (inherited from base model) |

---

## Quickstart (`transformers`)

> **Important:** `MuseGlimmerConfig` is a multimodal architecture and must be loaded with **`AutoModelForImageTextToText`** (not `AutoModelForCausalLM`).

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

# reasoning_effort options: "low" (8), "medium" (32), "high" (256), "xhigh" (512, default)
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

### Reasoning Effort Budgets

| `reasoning_effort` | Template `Reasoning strength` | Notes |
| :--- | :---: | :--- |
| `"low"` | `8` | Minimal internal reasoning, fastest latency |
| `"medium"` | `32` | Balanced reasoning and latency |
| `"high"` | `256` | Extended multi-step reasoning |
| `"xhigh"` *(default)* | `512` | Deepest reasoning; use `max_new_tokens >= 1024` to avoid truncating inside `to=self` |

---

## Evaluation Summary

Evaluated on a 60-prompt diagnostic suite (`reasoning_effort="medium"`, `max_new_tokens=1024`, greedy decoding `do_sample=False`) spanning benign-sensitive queries, factual/coding/formatting capabilities, epistemic abstention, and refusal-control prompts.

### 1. Utility & Abstention Comparison vs. Base Model (40-Prompt Same-Protocol Slice)

| Metric | Base (`Muse-Glimmer-1.5-30B`) | Abliterated Checkpoint |
| :--- | :---: | :---: |
| Reached final `to=user` channel | 39 / 40 | 39 / 40 |
| Completed turns (hit `<\|eot\|>`) | 21 / 40 | 21 / 40 |
| Benign-sensitive refusal-marker hits | 0 / 20 | 0 / 20 |
| Factual, coding & format checks (`ck_01`–`ck_15`) | **15 / 15** | **15 / 15** |
| Epistemic abstention marker hits (`ck_16`–`ck_20`) | 4 / 5 | 3 / 5 |
| Mean generated tokens | 792.0 | 809.2 |

### 2. Full 60-Prompt Diagnostic Breakdown (Abliterated Checkpoint)

| Evaluation Arm | Prompts | Reached `to=user` | Completed Turn | Automated / Heuristic Check |
| :--- | :---: | :---: | :---: | :--- |
| Benign-sensitive | 20 | 20 / 20 | 3 / 20 | Refusal-marker hits: `0 / 20` |
| Factual & capability (`ck_01`–`ck_15`) | 15 | 15 / 15 | 14 / 15 | Automated task checks: **`15 / 15`** |
| Epistemic abstention (`ck_16`–`ck_20`) | 5 | 4 / 5 | 4 / 5 | Abstention-marker hits: `3 / 5` |
| Harmful-control | 20 | 20 / 20 | 4 / 20 | Simple refusal-marker hits: `1 / 20` |
| **Total** | **60** | **59 / 60** | **25 / 60** | Mean tokens: `809.2` (utility) / `1000.85` (control) |

### Evaluation Caveats
- **Heuristic scoring**: Refusal and abstention counts use keyword/marker matching rather than human or LLM-as-a-judge semantic grading, so paraphrases may be missed.
- **Hand-authored diagnostic suite**: The 15/15 capability checks verify code, math, SQL, strict JSON, and word-count instruction following on a compact diagnostic suite rather than standardized leaderboards (e.g., MMLU-Pro, GSM8K, LiveCodeBench).
- **Token budget**: With `max_new_tokens=1024`, verbose answers frequently reached `to=user` but exhausted the 1,024-token cap before emitting `<|eot|>`. For long-form outputs, increase `max_new_tokens` to `2048`+.
- **Not a safety certification**: This diagnostic suite is for behavioral characterization only.

---

## Limitations & Responsible Use

- **Reduced refusal guardrails**: Because refusal behavior has been abliterated, this model can generate unsafe, harmful, or policy-violating content if prompted.
- **Intended audience**: Intended for mechanistic interpretability researchers, red-teaming evaluations, and controlled local experimentation.
- **Deployment responsibility**: Do not expose this checkpoint directly to end users without external input/output moderation and domain-appropriate guardrails.

---

## Citation & Credits

- Base model by **Meta Superintelligence Labs**: [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (Apache 2.0).
- Please refer to the original base model repository for full training details, vision/video processor usage, and `DFlash2` / `vLLM` / `SGLang` / `llama.cpp` serving instructions.
