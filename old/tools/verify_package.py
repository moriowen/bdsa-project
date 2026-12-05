"""Check the complete repository payload against its SHA-256 inventory; no inference."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IGNORED_PARTS = {".git", "__pycache__", ".pytest_cache", ".venv", ".venv-ice"}
EXTERNAL_WHEEL_DIRS = {
    "main/workspace/ice/provenance/wheels",
    "pilot/workspace/ice/provenance/wheels",
}


def included_payload(path, root):
    relative = path.relative_to(root)
    return (
        not any(part in IGNORED_PARTS for part in relative.parts)
        and path.name != ".DS_Store"
        and path.suffix not in {".pyc", ".pyo"}
        and not (path.suffix == ".whl" and relative.parent.as_posix() in EXTERNAL_WHEEL_DIRS)
        and relative.as_posix() != "ARTIFACT_MANIFEST.json"
    )


def verify(root):
    root = Path(root).resolve()
    manifest = json.loads((root / "ARTIFACT_MANIFEST.json").read_text())
    failures, listed = [], set()
    for entry in manifest["files"]:
        relative = Path(entry["path"])
        path = root / relative
        if relative.is_absolute() or ".." in relative.parts or not path.resolve().is_relative_to(root):
            failures.append({"path": entry["path"], "issue": "unsafe_path"})
            continue
        if relative.as_posix() in listed:
            failures.append({"path": entry["path"], "issue": "duplicate_entry"})
            continue
        listed.add(relative.as_posix())
        if not included_payload(path, root):
            failures.append({"path": entry["path"], "issue": "excluded_path_in_manifest"})
            continue
        if not path.is_file():
            failures.append({"path": entry["path"], "issue": "missing"})
            continue
        data = path.read_bytes()
        if len(data) != entry["bytes"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
            failures.append({"path": entry["path"], "issue": "content_mismatch"})
    present = {path.relative_to(root).as_posix() for path in root.rglob("*")
               if path.is_file() and included_payload(path, root)}
    failures.extend({"path": relative, "issue": "unlisted_file"} for relative in sorted(present - listed))
    return {"status": "failed" if failures else "passed", "files_checked": len(manifest["files"]),
            "payload_files_found": len(present), "failures": failures}


def main():
    report = verify(ROOT)
    print(json.dumps(report, indent=2))
    raise SystemExit(report["status"] != "passed")


if __name__ == "__main__":
    main()
