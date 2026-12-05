"""Verify the two archived CUDA wheels; no installation or inference."""
import argparse
import hashlib
import json
from pathlib import Path

EXPECTED = {
    "flash_attn-2.6.3-cp311-cp311-linux_x86_64.whl": (187328293, "25405479af3f6865c873ee3bbdfadcfccea9055355de78e7cd6b93170e9d4377"),
    "tiny_pkg-0.0.0-cp311-cp311-linux_x86_64.whl": (80461, "2516189b5df636f3f14cf5be195cf9e16f8a9db718e72b9d8a3e113b78ab54c1"),
}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    for name, (size, expected) in EXPECTED.items():
        path = args.directory / name
        if path.stat().st_size != size:
            raise SystemExit(f"Size mismatch: {name}")
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise SystemExit(f"SHA-256 mismatch: {name}")
    print(json.dumps({"status": "passed", "wheels_verified": len(EXPECTED)}))

if __name__ == "__main__":
    main()
