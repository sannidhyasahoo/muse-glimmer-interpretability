import sys
import modal

# Usage:
#   python sandbox.py cpu     -> cheap CPU-only sandbox for downloads & inspection
#   python sandbox.py gpu     -> RTX-PRO-6000 (96 GB) sandbox for model runs
mode = sys.argv[1] if len(sys.argv) > 1 else "cpu"
use_gpu = mode.lower() == "gpu"

app = modal.App.lookup("muse-sandbox", create_if_missing=True)
vol = modal.Volume.from_name("muse-glimmer-vol", create_if_missing=True)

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

print(f"Starting Modal Sandbox ({'RTX-PRO-6000 96GB' if use_gpu else 'CPU-only'})...")

sb = modal.Sandbox.create(
    "sleep", "infinity",
    app=app,
    image=image,
    volumes={"/vol": vol},
    gpu="RTX-PRO-6000" if use_gpu else None,
    timeout=1800,  # auto-terminates after 30 minutes
)

print(f"\nSandbox is LIVE!")
print(f"  Sandbox ID : {sb.object_id}")
print(f"  Shell cmd  : modal shell {sb.object_id}")
print(f"  Stop cmd   : python -c \"import modal; modal.Sandbox.from_id('{sb.object_id}').terminate()\"")
