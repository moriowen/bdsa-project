#!/usr/bin/env python3
"""Verify the retained pilot source/input package; no inference or withdrawn-result scoring."""
import hashlib
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "ARTIFACTS.json").read_text())
    for item in manifest["files"]:
        path = root / item["destination"]
        if not path.resolve().is_relative_to(root):
            raise ValueError("Unsafe inventory path")
        if not path.is_file():
            raise ValueError(f"Missing artifact: {item['destination']}")
        blob = path.read_bytes()
        if len(blob) != item["size_bytes"] or hashlib.sha256(blob).hexdigest() != item["sha256"]:
            raise ValueError(f"Artifact mismatch: {item['destination']}")
    print(json.dumps({"status": "passed", "source_input_files_verified": len(manifest["files"]),
                      "inference_executed": False, "historical_result_files_included": False,
                      "official_f1_recomputed": False}, indent=2))


if __name__ == "__main__":
    main()
