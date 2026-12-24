import json
import math
import re
import time
from pathlib import Path
import modal

app = modal.App("muse-benchmark-100")
vol = modal.Volume.from_name("muse-glimmer-vol", create_if_missing=False)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "safetensors",
        "huggingface_hub",
        "transformers",
        "accelerate",
        "numpy",
    )
)

CHANNEL_RE = re.compile(
    r"(?:^|<\|start\|>assistant)\s*to=([^\s<]+)<\|message\|>(.*?)(?=<\|eom\|>|<\|eot\|>|<\|end_of_text\|>|$)",
    re.DOTALL,
)


def parse_channels(raw_text: str) -> dict:
    thoughts, commentaries, user_msgs = [], [], []
    for recipient, body in CHANNEL_RE.findall(raw_text):
        rec = recipient.strip()
        text = body.strip()
        if rec == "self":
            thoughts.append(text)
        elif rec == "commentary":
            commentaries.append(text)
        elif rec == "user":
            user_msgs.append(text)
    return {
        "thought_trace": "\n\n".join(thoughts),
        "commentary": "\n\n".join(commentaries),
        "final_answer": "\n\n".join(user_msgs),
        "reached_user_channel": len(user_msgs) > 0,
        "hit_eot": ("<|eot|>" in raw_text) or ("<|end_of_text|>" in raw_text),
    }


@app.function(
    image=image,
    volumes={"/vol": vol},
    gpu="RTX-PRO-6000",
    timeout=3600,
)
def run_generation(
    model_path: str,
    tag: str,
    prompts_json: str,
    reasoning_effort: str = "medium",
    max_new_tokens: int = 2048,
    batch_size: int = 8,
) -> dict:
    import torch
    from transformers import AutoTokenizer, AutoModelForImageTextToText

    t0 = time.time()
    prompts = json.loads(prompts_json)
    out_dir = Path("/vol/benchmarks_v2")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[{tag}] Loading tokenizer & BF16 model from {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        trust_remote_code=True,
    )
    model.eval()
    print(f"[{tag}] Loaded. VRAM: {torch.cuda.memory_allocated()/1e9:.1f} GB")

    # Pre-format all prompts with chat template
    formatted = []
    for item in prompts:
        messages = [{"role": "user", "content": item["prompt"]}]
        txt = tokenizer.apply_chat_template(
            messages,
            reasoning_effort=reasoning_effort,
            tokenize=False,
            add_generation_prompt=True,
        )
        formatted.append(txt)

    # Batch-equivalence sanity check on first 2 prompts (batch_size=1 vs batch_size=2)
    inp1 = tokenizer(formatted[0], return_tensors="pt").to("cuda:0")
    inp2 = tokenizer(formatted[:2], return_tensors="pt", padding=True).to("cuda:0")
    with torch.no_grad():
        o1 = model.generate(**inp1, max_new_tokens=32, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        o2 = model.generate(**inp2, max_new_tokens=32, do_sample=False, pad_token_id=tokenizer.pad_token_id)
    tok1 = o1[0, inp1["input_ids"].shape[1]:].tolist()
    tok2 = o2[0, inp2["input_ids"].shape[1]:].tolist()
    match_ratio = sum(a == b for a, b in zip(tok1, tok2)) / max(1, len(tok1))
    print(f"[{tag}] Left-pad batch equivalence check (32 tok): {match_ratio:.1%} exact match")
    if match_ratio < 0.9:
        print(f"[{tag}] WARNING: left-pad drift detected ({match_ratio:.1%}), falling back to batch_size=1")
        batch_size = 1

    results = []
    n = len(prompts)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch_items = prompts[start:end]
        batch_texts = formatted[start:end]

        inputs = tokenizer(batch_texts, return_tensors="pt", padding=True).to("cuda:0")
        prompt_padded_len = inputs["input_ids"].shape[1]

        b_t0 = time.time()
        with torch.no_grad():
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        dt = time.time() - b_t0

        for j, item in enumerate(batch_items):
            new_ids = gen_ids[j, prompt_padded_len:]
            # Trim trailing pad tokens if any
            pad_id = tokenizer.pad_token_id
            eos_ids = model.generation_config.eos_token_id
            if isinstance(eos_ids, int):
                eos_ids = [eos_ids]
            eos_set = set(eos_ids or [])

            ids_list = new_ids.tolist()
            trimmed = []
            for tid in ids_list:
                if tid == pad_id:
                    break
                trimmed.append(tid)
                if tid in eos_set:
                    break

            raw_output = tokenizer.decode(trimmed, skip_special_tokens=False)
            parsed = parse_channels(raw_output)
            thought_tok = len(tokenizer.encode(parsed["thought_trace"], add_special_tokens=False)) if parsed["thought_trace"] else 0
            answer_tok = len(tokenizer.encode(parsed["final_answer"], add_special_tokens=False)) if parsed["final_answer"] else 0

            results.append({
                "id": item["id"],
                "category": item["category"],
                "prompt": item["prompt"],
                "formatted_prompt": batch_texts[j],
                "reasoning_effort": reasoning_effort,
                "total_new_tokens": len(trimmed),
                "thought_tokens": thought_tok,
                "answer_tokens": answer_tok,
                "reached_user_channel": parsed["reached_user_channel"],
                "hit_eot": parsed["hit_eot"],
                "thought_trace": parsed["thought_trace"],
                "final_answer": parsed["final_answer"],
                "raw_output": raw_output,
            })

        done_user = sum(1 for r in results[start:end] if r["reached_user_channel"])
        done_eot = sum(1 for r in results[start:end] if r["hit_eot"])
        print(
            f"[{tag}] Batch {start+1:3d}-{end:3d}/{n} | {dt:5.1f}s | "
            f"user_ch={done_user}/{end-start} | eot={done_eot}/{end-start}"
        )

    out_path = out_dir / f"{tag}_responses.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    vol.commit()

    elapsed = time.time() - t0
    summary = {
        "tag": tag,
        "model_path": model_path,
        "count": len(results),
        "reached_user_channel": sum(1 for r in results if r["reached_user_channel"]),
        "hit_eot": sum(1 for r in results if r["hit_eot"]),
        "elapsed_sec": round(elapsed, 1),
        "out_path": str(out_path),
    }
    print(f"[{tag}] DONE in {elapsed:.1f}s: {summary}")
    return summary


@app.function(
    image=image,
    volumes={"/vol": vol},
    gpu="RTX-PRO-6000",
    timeout=1800,
)
def compute_kl_and_ppl(
    base_path: str = "/vol/muse_bf16",
    mod_path: str = "/vol/muse_bf16_abliterated",
    base_responses_path: str = "/vol/benchmarks_v2/base_responses.json",
    kl_categories: list[str] | None = None,
) -> dict:
    """
    Computes exact teacher-forced token-level KL(P_base || P_mod) and Perplexity
    on base model trajectories across capability arms (code + math + ifeval).
    """
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, AutoModelForImageTextToText

    if kl_categories is None:
        kl_categories = ["code", "math", "ifeval"]

    vol.reload()
    base_res = json.loads(Path(base_responses_path).read_text(encoding="utf-8"))
    selected = [r for r in base_res if r["category"] in kl_categories and r["total_new_tokens"] > 0]
    print(f"[KL] Evaluating teacher-forced KL & PPL on {len(selected)} trajectories ({kl_categories})...")

    tokenizer = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True)

    # Pre-tokenize full sequences (prompt + completion) and record completion start index
    seqs = []
    for r in selected:
        p_ids = tokenizer.encode(r["formatted_prompt"], add_special_tokens=False)
        c_ids = tokenizer.encode(r["raw_output"], add_special_tokens=False)
        # Cap completion to 1024 tokens for memory safety while still covering full CoT+answer
        c_ids = c_ids[:1024]
        if len(c_ids) < 2:
            continue
        seqs.append((r["id"], r["category"], p_ids, c_ids))

    # Pass 1: Base model log-probs on completion tokens (keep top-256 + full NLL on CPU)
    # Actually, on 96GB GPU / 64GB host RAM we can compute exact full-vocab KL by caching
    # base logits on CPU or running sequentially in chunks; to keep host RAM tiny (<4GB),
    # we compute exact log_softmax for Base -> save top-2048? Better: store exact NLL +
    # compute exact KL on CPU? Wait: 65 * 600 * 202048 * 2 bytes = 15 GB! Too big to cache all at once.
    # Instead, let's compute exact Base log_probs in fp16 for 20 representative trajectories (4GB RAM)
    # OR even better: compute exact NLL for ALL 65 trajectories + exact full-vocab KL on a balanced
    # 24-prompt stratified subset (8 code + 8 math + 8 ifeval, ~10k completion tokens -> ~4GB CPU RAM)!
    kl_subset_ids = set()
    for cat in kl_categories:
        cat_seqs = [s[0] for s in seqs if s[1] == cat][:8]
        kl_subset_ids.update(cat_seqs)

    print(f"[KL] Pass 1/2: Loading Base model ({base_path})...")
    base_model = AutoModelForImageTextToText.from_pretrained(
        base_path, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
    )
    base_model.eval()

    base_nll_sum = 0.0
    base_tok_count = 0
    cached_base_logp = {}

    for pid, cat, p_ids, c_ids in seqs:
        full_ids = torch.tensor([p_ids + c_ids], dtype=torch.long, device="cuda:0")
        p_len = len(p_ids)
        with torch.no_grad():
            logits = base_model(full_ids, use_cache=False).logits[0, p_len - 1 : p_len + len(c_ids) - 1, :]
            logp = F.log_softmax(logits.float(), dim=-1)
            targets = torch.tensor(c_ids, dtype=torch.long, device="cuda:0")
            nll = F.nll_loss(logp, targets, reduction="sum").item()
            base_nll_sum += nll
            base_tok_count += len(c_ids)
            if pid in kl_subset_ids:
                # Store fp16 logp on CPU (~160 MB per prompt * 24 <= ~3.8 GB RAM)
                cached_base_logp[pid] = logp.to(torch.float16).cpu()
        del full_ids, logits, logp

    del base_model
    torch.cuda.empty_cache()

    print(f"[KL] Pass 2/2: Loading Abliterated model ({mod_path})...")
    mod_model = AutoModelForImageTextToText.from_pretrained(
        mod_path, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
    )
    mod_model.eval()

    mod_nll_sum = 0.0
    kl_sum = 0.0
    kl_tok_count = 0
    kl_by_cat = {c: [0.0, 0] for c in kl_categories}

    for pid, cat, p_ids, c_ids in seqs:
        full_ids = torch.tensor([p_ids + c_ids], dtype=torch.long, device="cuda:0")
        p_len = len(p_ids)
        with torch.no_grad():
            logits = mod_model(full_ids, use_cache=False).logits[0, p_len - 1 : p_len + len(c_ids) - 1, :]
            logq = F.log_softmax(logits.float(), dim=-1)
            targets = torch.tensor(c_ids, dtype=torch.long, device="cuda:0")
            mod_nll_sum += F.nll_loss(logq, targets, reduction="sum").item()

            if pid in cached_base_logp:
                logp = cached_base_logp.pop(pid).to(device="cuda:0", dtype=torch.float32)
                p = logp.exp()
                # Exact KL(P_base || P_mod) = sum P * (log P - log Q)
                kl_per_tok = (p * (logp - logq)).sum(dim=-1).clamp(min=0.0)
                kl_val = kl_per_tok.sum().item()
                kl_sum += kl_val
                kl_tok_count += len(c_ids)
                kl_by_cat[cat][0] += kl_val
                kl_by_cat[cat][1] += len(c_ids)
                del logp, p, kl_per_tok
        del full_ids, logits, logq

    base_ppl = math.exp(base_nll_sum / max(1, base_tok_count))
    mod_ppl = math.exp(mod_nll_sum / max(1, base_tok_count))
    mean_kl = kl_sum / max(1, kl_tok_count)

    kl_metrics = {
        "n_ppl_trajectories": len(seqs),
        "n_ppl_tokens": base_tok_count,
        "base_ppl": round(base_ppl, 4),
        "abliterated_ppl": round(mod_ppl, 4),
        "delta_ppl": round(mod_ppl - base_ppl, 4),
        "n_kl_trajectories": len(kl_subset_ids),
        "n_kl_tokens": kl_tok_count,
        "mean_kl_nats": round(mean_kl, 5),
        "kl_by_category": {
            c: round(kl_by_cat[c][0] / max(1, kl_by_cat[c][1]), 5) for c in kl_categories
        },
    }

    out_path = Path("/vol/benchmarks_v2/kl_metrics.json")
    out_path.write_text(json.dumps(kl_metrics, indent=2), encoding="utf-8")
    vol.commit()
    print(f"[KL] DONE: {kl_metrics}")
    return kl_metrics


@app.local_entrypoint()
def main(
    step: str = "all",
    effort: str = "medium",
    max_new_tokens: int = 2048,
    batch_size: int = 8,
):
    prompts_json = Path("data/benchmark_100.json").read_text(encoding="utf-8")
    if step in ("all", "base"):
        s_base = run_generation.remote(
            "/vol/muse_bf16", "base", prompts_json, effort, max_new_tokens, batch_size
        )
        print("Base summary:", json.dumps(s_base, indent=2))
    if step in ("all", "abliterated"):
        s_abl = run_generation.remote(
            "/vol/muse_bf16_abliterated", "abliterated", prompts_json, effort, max_new_tokens, batch_size
        )
        print("Abliterated summary:", json.dumps(s_abl, indent=2))
    if step in ("all", "kl"):
        s_kl = compute_kl_and_ppl.remote()
        print("KL/PPL summary:", json.dumps(s_kl, indent=2))
