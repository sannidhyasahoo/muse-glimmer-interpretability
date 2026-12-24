import json
from pathlib import Path

import modal

app = modal.App("sanitize-muse-benchmark")
vol = modal.Volume.from_name("muse-glimmer-vol", create_if_missing=False)


@app.function(volumes={"/vol": vol}, timeout=300)
def sanitize():
    path = Path("/vol/results_abliterated_medium/benchmark.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    for result in payload.get("results", []):
        result.pop("answer", None)
        result["answer_text_retained"] = False
    payload["summary"]["answers_redacted_after_metric_extraction"] = True
    payload["summary"]["notes"] += " Completion text was removed after deriving aggregate and per-item heuristic metrics."
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    vol.commit()
    return {
        "redacted_records": len(payload.get("results", [])),
        "answer_text_retained": any("answer" in r for r in payload.get("results", [])),
    }


@app.local_entrypoint()
def main():
    print(json.dumps(sanitize.remote(), indent=2))
