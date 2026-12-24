import modal
app = modal.App("lucid-inspect")
vol = modal.Volume.from_name("muse-glimmer-vol", create_if_missing=False)
image = modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12").pip_install("lucid-toolkit[all,vllm]", "huggingface_hub[hf_transfer]")
@app.function(image=image, volumes={"/vol":vol}, gpu="H100", timeout=600)
def inspect_lucid():
    import importlib.util, glob, os
    spec = importlib.util.find_spec("lucid")
    print("SPEC", spec)
    print("FILES")
    for p in glob.glob(spec.submodule_search_locations[0] + "/**/*.py", recursive=True):
        print(p)
    print("LOADER_MATCHES")
    for root, dirs, files in os.walk(spec.submodule_search_locations[0]):
        for fn in files:
            if fn.endswith(".py"):
                path=os.path.join(root,fn)
                try:
                    s=open(path,encoding="utf-8").read()
                except Exception:
                    continue
                if "AutoModelForCausalLM" in s or "AutoModelForImageTextToText" in s:
                    print(path)
                    for i,line in enumerate(s.splitlines(),1):
                        if "AutoModelForCausalLM" in line or "AutoModelForImageTextToText" in line:
                            print(i, line)
@app.local_entrypoint()
def main(): inspect_lucid.remote()
