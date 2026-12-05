"""Fetch official pinned weight checksums; optionally download/verify safetensors.

No model is loaded and no inference is performed by this script.
Authentication uses the normal Hugging Face token store or HF_TOKEN.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"
REVISION = "8afb486c1db24fe5011ec46dfbe5b5dccdb575c2"
METADATA_FILES = ["config.json", "tokenizer_config.json", "tokenizer.json",
                  "special_tokens_map.json", "generation_config.json"]


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models" / "llama3-8b-instruct")
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_CACHE", str(ROOT / ".cache" / "huggingface-hub"))
    from huggingface_hub import HfApi, snapshot_download, hf_hub_download

    info = HfApi().model_info(MODEL, revision=REVISION, files_metadata=True)
    if info.sha != REVISION:
        raise RuntimeError("Official model revision mismatch")
    files = {}
    for file in info.siblings:
        name = file.rfilename
        if not name.endswith(".safetensors"):
            continue
        if "/" in name or not file.lfs:
            raise RuntimeError("Unexpected weight file layout")
        lfs = file.lfs
        sha = lfs["sha256"] if isinstance(lfs, dict) else lfs.sha256
        size = lfs["size"] if isinstance(lfs, dict) else lfs.size
        if len(sha) != 64 or size <= 0:
            raise RuntimeError("Missing official LFS digest or size")
        files[name] = {"sha256": sha, "size": size}
    if len(files) != 4:
        raise RuntimeError("Expected four safetensors shards")
    weight_files = set(files)
    index_name = "model.safetensors.index.json"
    index_path = Path(hf_hub_download(MODEL, index_name, revision=REVISION))
    index = json.loads(index_path.read_text())
    if set(index["weight_map"].values()) != weight_files:
        raise RuntimeError("Official index references unexpected shards")
    files[index_name] = {"sha256": digest(index_path), "size": index_path.stat().st_size}
    manifest = {
        "model_id": MODEL, "revision": REVISION,
        "source": f"https://huggingface.co/api/models/{MODEL}/revision/{REVISION}?blobs=true",
        "files": files, "status": "official_checksums_fetched_weights_not_downloaded",
        "snapshot_path": str(args.model_dir.resolve()),
    }
    target = ROOT / "model_weights_manifest.json"
    target.write_text(json.dumps(manifest, indent=2) + "\n")
    if args.download:
        snapshot_download(
            MODEL, revision=REVISION, local_dir=str(args.model_dir),
            allow_patterns=METADATA_FILES + ["model.safetensors.index.json"] + list(files),
            max_workers=2,
        )
        for name, record in files.items():
            path = args.model_dir / name
            if path.stat().st_size != record["size"] or digest(path) != record["sha256"]:
                raise RuntimeError(f"Official weight verification failed: {name}")
        prep = json.loads((ROOT / "preparation" / "preparation_manifest.json").read_text())
        for name in METADATA_FILES:
            if digest(args.model_dir / name) != prep["model_metadata_file_sha256"][name]:
                raise RuntimeError(f"Official metadata verification failed: {name}")
        index = json.loads((args.model_dir / "model.safetensors.index.json").read_text())
        if set(index["weight_map"].values()) != weight_files:
            raise RuntimeError("Weight index references unexpected shards")
        manifest["status"] = "downloaded_and_sha256_verified_no_inference"
        manifest["index_sha256"] = digest(args.model_dir / "model.safetensors.index.json")
        target.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"status": manifest["status"], "weight_bytes": sum(files[name]["size"] for name in weight_files),
                      "manifest": str(target)}))


if __name__ == "__main__":
    main()
