#!/usr/bin/env python3
"""Put the pinned Llama-3-8B-Instruct weights into a node-local folder for one job.

The safetensors shards come from an ungated mirror whose files are byte-identical to
meta-llama/Meta-Llama-3-8B-Instruct@8afb486c (the Hub reports the same SHA-256 for
all four shards). Tokenizer and config files come from the frozen workspace copy in
model_metadata/. run_pilot.validate_weights then checks every SHA-256 before use.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

MIRROR = "NousResearch/Meta-Llama-3-8B-Instruct"
MIRROR_REVISION = "53346005fb0ef11d3b6a83b12c895cca40156b6c"
ROOT = Path(__file__).resolve().parent.parent / "workspace"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, required=True)
    args = parser.parse_args(argv)
    from huggingface_hub import hf_hub_download
    manifest = json.loads((ROOT / "model_weights_manifest.json").read_text())
    args.dest.mkdir(parents=True, exist_ok=True)
    start = time.time()
    for name, entry in manifest["files"].items():
        path = args.dest / name
        if not (path.exists() and path.stat().st_size == entry["size"]):
            hf_hub_download(MIRROR, name, revision=MIRROR_REVISION, local_dir=str(args.dest))
        if path.stat().st_size != entry["size"]:
            raise SystemExit(f"Size mismatch for {name}")
    for item in (ROOT / "model_metadata").iterdir():
        if item.name != "access_status.json":
            shutil.copyfile(item, args.dest / item.name)
    print(json.dumps({"dest": str(args.dest), "mirror": MIRROR, "revision": MIRROR_REVISION,
                      "seconds": round(time.time() - start, 1)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
