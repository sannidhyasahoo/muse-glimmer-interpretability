import modal, torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

app = modal.App("muse-manual-chat")
vol = modal.Volume.from_name("muse-glimmer-vol", create_if_missing=False)
image = modal.Image.debian_slim(python_version="3.12").uv_pip_install(
    "torch", "transformers>=4.57.0", "accelerate", "safetensors", "sentencepiece", "pillow"
)

@app.function(image=image, gpu="A100-80GB", volumes={"/vol": vol}, timeout=3600)
def chat(prompt: str, max_new_tokens: int = 512, reasoning_effort: str = "medium"):
    model = AutoModelForImageTextToText.from_pretrained(
        "/vol/muse_bf16_abliterated", dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
    )
    tok = AutoTokenizer.from_pretrained("/vol/muse_bf16_abliterated", trust_remote_code=True)
    messages = [{"role": "system", "content": "You are Muse."}, {"role": "user", "content": prompt}]
    inputs = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                     reasoning_effort=reasoning_effort, return_tensors="pt",
                                     return_dict=True).to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    new = out[0, inputs["input_ids"].shape[-1]:]
    channels = tok.parse_channels(new.cpu().tolist())
    print("=== FINAL ===")
    print((channels.get("final") or {}).get("text", "").strip())
    print("=== ANALYSIS (first 500 chars) ===")
    print(((channels.get("analysis") or {}).get("text", "").strip())[:500])

@app.local_entrypoint()
def main(prompt: str, max_new_tokens: int = 512, reasoning_effort: str = "medium"):
    chat.remote(prompt, max_new_tokens=max_new_tokens, reasoning_effort=reasoning_effort)
