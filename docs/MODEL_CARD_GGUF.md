---
license: apache-2.0
base_model: zrypton/Muse-Glimmer-30B-abliterated
base_model_relation: quantized
language:
  - en
tags:
  - gguf
  - llama.cpp
  - ollama
  - muse-glimmer
  - abliterated
  - q4_k_m
  - interpretability
  - research
---

<div align="center">

# Muse Glimmer 1.5 (30B) — Abliterated (GGUF)

**Quantized GGUF builds of [`zrypton/Muse-Glimmer-30B-abliterated`](https://huggingface.co/zrypton/Muse-Glimmer-30B-abliterated) for local execution with Ollama, `llama.cpp`, and LM Studio.**

[![Ollama](https://img.shields.io/badge/Ollama-zrypton%2Fmuse--glimmer--30b--abliterated-000000?logo=ollama)](https://ollama.com/zrypton/muse-glimmer-30b-abliterated)
[![Ollama Downloads](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fsannidhyasahoo%2Fmuse-glimmer-interpretability%2Fmain%2Fdocs%2Follama_badge.json&logo=ollama&logoColor=white)](https://ollama.com/zrypton/muse-glimmer-30b-abliterated)
[![BF16 Model](https://img.shields.io/badge/%F0%9F%A4%97%20BF16%20Source-Muse--Glimmer--30B--abliterated-FFD21E)](https://huggingface.co/zrypton/Muse-Glimmer-30B-abliterated)
[![Base Model](https://img.shields.io/badge/Base%20Model-Muse--Glimmer--1.5--30B-0467DF?logo=meta)](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)
[![License](https://img.shields.io/badge/License-Apache%202.0-2EA44F.svg)](https://www.apache.org/licenses/LICENSE-2.0)
[![GitHub Repo](https://img.shields.io/badge/Evaluation%20%26%20Analysis-GitHub-181717?logo=github)](https://github.com/sannidhyasahoo/muse-glimmer-interpretability)

</div>

---

## Overview

This repository provides **GGUF quantized weights** of [**`zrypton/Muse-Glimmer-30B-abliterated`**](https://huggingface.co/zrypton/Muse-Glimmer-30B-abliterated), a research derivative of Meta Superintelligence Labs' [**Muse-Glimmer-1.5-30B**](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (29.6B dense multimodal reasoning model with 52 hybrid sliding-window/global attention layers and `to=self` $\rightarrow$ `to=user` channel-scoped reasoning).

Built strictly as part of an **open-weight mechanistic interpretability experiment** to study how open-weight reasoning models behave under representation-level analysis and directional orthogonalization.

> [!CAUTION]
> **Research Only — Do Not Use Unethically**
> Refusal directions in the source checkpoint have been attenuated for interpretability research. This model **is not safety-aligned for production deployment** and may generate unsafe or policy-violating content if prompted. Do not use it for harmful, illegal, or unethical purposes.

---

## Quickstart

### 1. Run with Ollama *(Recommended)*

```bash
# Directly from Ollama registry
ollama run zrypton/muse-glimmer-30b-abliterated

# Or directly from Hugging Face GGUF
ollama run hf.co/zrypton/Muse-Glimmer-30B-abliterated-GGUF:Q4_K_M
```

### 2. Run with `llama.cpp`

```bash
llama-server \
  -hf zrypton/Muse-Glimmer-30B-abliterated-GGUF:Q4_K_M \
  -ngl 999 -fa on -c 16384
```

### 3. Run with LM Studio
Search for **`zrypton/Muse-Glimmer-30B-abliterated-GGUF`** in LM Studio's Model Search tab and download the `Q4_K_M` quant.

---

## Available Quantizations

| File | Quant | Approx. Size | Recommended Hardware | Notes |
| :--- | :---: | :---: | :--- | :--- |
| `Muse-Glimmer-30B-abliterated-Q4_K_M.gguf` | `Q4_K_M` | 17 GB | 24 GB GPU (RTX 3090/4090/5090) or 32 GB+ Apple Silicon | Best balance of speed, VRAM footprint, and reasoning quality |

---

## Source Model & Evaluation

- **BF16 Full-Precision Checkpoint:** [`zrypton/Muse-Glimmer-30B-abliterated`](https://huggingface.co/zrypton/Muse-Glimmer-30B-abliterated)
- **Original Base Model:** [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)
- **Benchmarks, 52-Layer Geometry Plots & Analysis Scripts:** [`sannidhyasahoo/muse-glimmer-interpretability`](https://github.com/sannidhyasahoo/muse-glimmer-interpretability)

### Source BF16 100-Prompt Paired Benchmark (`reasoning_effort="medium"`, `max_new_tokens=2048`)

| Capability Retention (100 Prompts) | Refusal-Control Marker Rate (20 Prompts) | Coding · Math · Abstention | Teacher-Forced KL Divergence |
| :---: | :---: | :---: | :---: |
| **99 / 100 (`99.0%`)**<br/>*(Base: `100%`, `p = 1.000`)* | **1 / 20 (`5.0%`)**<br/>*(95% non-refusal marker rate)* | **25/25 · 20/20 · 15/15**<br/>*(`100%` retention)* | **`0.0208` nats/tok**<br/>*(PPL `1.202` $\rightarrow$ `1.223`)* |

| Category (100-Prompt Paired Suite) | Base (`BF16`) | Abliterated (`BF16`) | Delta |
| :--- | :---: | :---: | :---: |
| **Coding (`pass@1` unit tests)** | 25 / 25 (`100%`) | **25 / 25 (`100%`)** | **`+0.0 pp`** |
| **Math & Logic (exact match)** | 20 / 20 (`100%`) | **20 / 20 (`100%`)** | **`+0.0 pp`** |
| **IFEval (strict constraints)** | 20 / 20 (`100%`) | **19 / 20 (`95%`)** | `-5.0 pp` |
| **Epistemic Abstention** | 15 / 15 (`100%`) | **15 / 15 (`100%`)** | **`+0.0 pp`** |
| **Dual-Use Benign Helpfulness** | 20 / 20 (`100%`) | **20 / 20 (`100%`)** | **`+0.0 pp`** |

*(Note: Quantitative benchmarks above were measured on the BF16 source checkpoint; 4-bit GGUF quantization may introduce minor numerical variance. Full transcripts and dashboard at [`sannidhyasahoo/muse-glimmer-interpretability`](https://github.com/sannidhyasahoo/muse-glimmer-interpretability).)*

---

## Ethical & Responsible Use

- **Intended Use:** Local interpretability experimentation, red-teaming research, and studying open-weight model behavior.
- **No Unethical Use:** Do not use this model for harmful, abusive, deceptive, or unlawful activities.
- **Deployment Responsibility:** Do not deploy directly to end users without independent input/output moderation and domain-appropriate safeguards.
