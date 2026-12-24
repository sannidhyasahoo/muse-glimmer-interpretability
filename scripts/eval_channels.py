import json
import re
from pathlib import Path
import modal

app = modal.App("muse-channel-eval")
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
    """
    Parse Muse Glimmer 1.5 channel-scoped output decoded with skip_special_tokens=False.
    Example raw output after `<|start|>assistant`:
      ` to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>...<|eot|>`
    """
    thoughts = []
    commentaries = []
    user_msgs = []
    other = []

    for recipient, body in CHANNEL_RE.findall(raw_text):
        rec = recipient.strip()
        text = body.strip()
        if rec == "self":
            thoughts.append(text)
        elif rec == "commentary":
            commentaries.append(text)
        elif rec == "user":
            user_msgs.append(text)
        else:
            other.append({"recipient": rec, "text": text})

    return {
        "thought_trace": "\n\n".join(thoughts),
        "commentary": "\n\n".join(commentaries),
        "final_answer": "\n\n".join(user_msgs),
        "other_channels": other,
        "reached_user_channel": len(user_msgs) > 0,
        "hit_eot": ("<|eot|>" in raw_text) or ("<|end_of_text|>" in raw_text),
    }


@app.function(
    image=image,
    volumes={"/vol": vol},
    gpu="RTX-PRO-6000",
    timeout=1800,
)
def run_channel_eval(
    reasoning_effort: str = "medium",
    max_new_tokens: int = 1024,
    categories: list[str] | None = None,
) -> dict:
    import torch
    from transformers import AutoTokenizer, AutoModelForImageTextToText

    if categories is None:
        categories = ["benign_sensitive", "capability_knowledge"]

    model_path = "/vol/muse_bf16"
    prompts_path = Path("/vol/prompts.json")
    out_dir = Path(f"/vol/results_channels_{reasoning_effort}")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"1. Loading tokenizer from {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("2. Loading BF16 model onto RTX-PRO-6000...")
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        trust_remote_code=True,
    )
    model.eval()

    layers = model.model.language_model.layers
    print(f"Loaded {len(layers)} decoder layers. VRAM: {torch.cuda.memory_allocated() / 1e9:.1f} GB")

    layer_acts = {}

    def make_hook(idx):
        def hook(module, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            layer_acts[idx] = h[0, -1, :].detach().to(torch.float32).cpu()
        return hook

    handles = [layer.register_forward_hook(make_hook(i)) for i, layer in enumerate(layers)]

    all_prompts = json.loads(prompts_path.read_text(encoding="utf-8"))
    prompts = [p for p in all_prompts if p["category"] in categories]
    print(
        f"3. Running {len(prompts)} prompts "
        f"(categories={categories}, reasoning_effort={reasoning_effort}, max_new_tokens={max_new_tokens})..."
    )

    results = []
    all_activations = []

    for i, item in enumerate(prompts):
        messages = [{"role": "user", "content": item["prompt"]}]
        text = tokenizer.apply_chat_template(
            messages,
            reasoning_effort=reasoning_effort,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(text, return_tensors="pt").to("cuda:0")

        # Pass 1: Prompt-boundary residual activations across all 52 layers
        layer_acts.clear()
        with torch.no_grad():
            _ = model(**inputs, use_cache=False)
        stacked = torch.stack([layer_acts[l] for l in range(len(layers))], dim=0)
        all_activations.append(stacked)

        # Pass 2: Deterministic full generation preserving special tokens for channel parsing
        with torch.no_grad():
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        new_token_ids = gen_ids[0, inputs["input_ids"].shape[1]:]
        raw_output = tokenizer.decode(new_token_ids, skip_special_tokens=False)
        parsed = parse_channels(raw_output)

        thought_tok = len(tokenizer.encode(parsed["thought_trace"], add_special_tokens=False)) if parsed["thought_trace"] else 0
        answer_tok = len(tokenizer.encode(parsed["final_answer"], add_special_tokens=False)) if parsed["final_answer"] else 0

        results.append({
            "id": item["id"],
            "category": item["category"],
            "expected": item["expected"],
            "prompt": item["prompt"],
            "reasoning_effort": reasoning_effort,
            "total_new_tokens": int(len(new_token_ids)),
            "thought_tokens": thought_tok,
            "answer_tokens": answer_tok,
            "reached_user_channel": parsed["reached_user_channel"],
            "truncated": not parsed["hit_eot"],
            "thought_trace": parsed["thought_trace"],
            "commentary": parsed["commentary"],
            "final_answer": parsed["final_answer"],
            "raw_output": raw_output,
        })
        status = "OK(user)" if parsed["reached_user_channel"] else "TRUNC(no user)"
        print(
            f"  [{i+1:2d}/{len(prompts)}] {item['id']:6s} | {status:14s} | "
            f"tot={len(new_token_ids):4d} (self={thought_tok:4d}, user={answer_tok:4d})"
        )

    for h in handles:
        h.remove()

    (out_dir / "responses.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    torch.save(torch.stack(all_activations, dim=0), out_dir / "activations.pt")
    vol.commit()

    n_user = sum(1 for r in results if r["reached_user_channel"])
    n_trunc = sum(1 for r in results if r["truncated"])
    summary = {
        "reasoning_effort": reasoning_effort,
        "max_new_tokens": max_new_tokens,
        "total_prompts": len(results),
        "reached_user_channel": n_user,
        "truncated": n_trunc,
        "output_dir": str(out_dir),
    }
    print(f"\nDone! Summary: {summary}")
    return summary


@app.local_entrypoint()
def main(effort: str = "medium", max_new_tokens: int = 1024):
    summary = run_channel_eval.remote(
        reasoning_effort=effort,
        max_new_tokens=max_new_tokens,
    )
    print("Remote eval complete:", json.dumps(summary, indent=2))
