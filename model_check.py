import modal

volume = modal.Volume.from_name("muse-glimmer-vol")
app = modal.App("check-muse")

@app.function(
    volumes={"/cache": volume},
    gpu="H100",
    timeout=600,
)
def check():
    import os
    path = "/cache/muse_bf16"
    print("Path exists:", os.path.exists(path))
    print("Files:", sorted(os.listdir(path))[:15])
    # Confirm key files are present
    for f in ["config.json", "tokenizer.json", "model.safetensors.index.json"]:
        print(f, "->", os.path.exists(os.path.join(path, f)))
    return "ok"

@app.local_entrypoint()
def main():
    check.remote()