import modal

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .pip_install("lucid-toolkit[all,vllm]", "huggingface_hub[hf_transfer]", "accelerate")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

volume = modal.Volume.from_name("muse-glimmer-vol")
app = modal.App("lucid-muse", image=image)

@app.function(
    gpu="RTX-PRO-6000",
    volumes={"/vol": volume},
    timeout=3600 * 4,
)
def run():
    import os
    import subprocess
    import torch

    os.environ["HF_HOME"] = "/vol/hf"
    os.environ["HF_HUB_CACHE"] = "/vol/hf/hub"

    model_path = "/vol/muse_bf16"
    out_path = "/vol/muse_bf16_abliterated"

    print("Preflight: loading Muse through its registered multimodal class...")
    from transformers import AutoTokenizer, AutoModelForImageTextToText

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        trust_remote_code=True,
    )
    print("Preflight passed:", type(model).__name__)
    print("Layers:", len(model.model.language_model.layers))
    print("VRAM GB:", torch.cuda.memory_allocated() / 1e9)

    del model
    del tokenizer
    torch.cuda.empty_cache()

    cmd = [
        "lucid", "run",
        model_path,
        "-o", out_path,
        "--budget", "balanced",
        "--task", "refusal",
        "--backend", "hf_torch",
        "--skip-preflight",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout)
    print(r.stderr)
    if r.returncode != 0:
        raise RuntimeError(r.stderr)

    volume.commit()
    return out_path

@app.local_entrypoint()
def main():
    with modal.enable_output():
        run.remote()