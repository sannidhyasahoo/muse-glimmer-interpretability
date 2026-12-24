import modal
app = modal.App("lucid-inspect-source")
vol = modal.Volume.from_name("muse-glimmer-vol", create_if_missing=False)
image = modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12").pip_install("lucid-toolkit[all,vllm]", "huggingface_hub[hf_transfer]")
@app.function(image=image, volumes={"/vol":vol}, gpu="RTX-PRO-6000", timeout=900)
def inspect_source():
    p="/usr/local/lib/python3.12/site-packages/lucid/capture/hf_loader.py"
    print(open(p,encoding="utf-8").read())
@app.local_entrypoint()
def main(): inspect_source.remote()
