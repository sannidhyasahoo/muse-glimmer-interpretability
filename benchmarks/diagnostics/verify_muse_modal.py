import modal
app = modal.App("verify-muse-output")
vol = modal.Volume.from_name("muse-glimmer-vol", create_if_missing=False)
image = modal.Image.debian_slim(python_version="3.11").pip_install("torch", "safetensors", "huggingface_hub", "transformers", "accelerate")
@app.function(image=image, volumes={"/vol":vol}, gpu="RTX-PRO-6000", timeout=1800)
def verify_output():
    import os, torch
    from transformers import AutoTokenizer, AutoModelForImageTextToText
    base="/vol/muse_bf16"
    out="/vol/muse_bf16_abliterated"
    print("BASE", os.path.exists(base), os.path.exists(base+"/config.json"))
    print("OUT", os.path.exists(out), os.listdir(out)[:20] if os.path.exists(out) else None)
    tokenizer=AutoTokenizer.from_pretrained(out, trust_remote_code=True)
    model=AutoModelForImageTextToText.from_pretrained(out, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True)
    print("MODEL", type(model).__name__, "LAYERS", len(model.model.language_model.layers))
    print("VRAM", torch.cuda.memory_allocated()/1e9)
    return {"output_exists": os.path.exists(out), "layers": len(model.model.language_model.layers)}
@app.local_entrypoint()
def main(): print(verify_output.remote())
