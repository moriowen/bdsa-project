#!/usr/bin/env python3
"""Create and verify seven deterministic, byte-preserving experiment archives.

Packaging uses only the Python standard library. It does not modify a run,
perform inference, download anything, or publish artifacts.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import tarfile
import tempfile

METHODS = ("FullKV", "snapkv", "pyramidkv", "adakv", "headkv")
# Match ice/run_experiment.py's frozen result_manifest() exclusion rule.
MANIFEST_EXCLUDED_NAMES = frozenset((".lock", "batch_status.json", "batch_status.json.tmp", "result_manifest.json"))
CHUNK_SIZE = 1024 * 1024


def require(condition, message):
    if not condition:
        raise ValueError("Result packaging: " + message)


def safe_relative(value):
    require(isinstance(value, str) and value, "empty or non-text relative path")
    require("\\" not in value and not any(ord(char) < 32 or ord(char) == 127 for char in value),
            "unsafe path characters")
    path = PurePosixPath(value)
    require(not path.is_absolute() and path.as_posix() == value
            and all(part not in ("", ".", "..") for part in path.parts), "unsafe or noncanonical relative path: " + value)
    return path


def checked_absolute(value):
    path = Path(value)
    require(".." not in path.parts, "parent traversal is not allowed in command paths")
    path = path if path.is_absolute() else Path.cwd() / path
    for component in (*reversed(path.parents), path):
        require(not component.is_symlink(), "symbolic link in command path: " + str(component))
    return path


def sha256_stream(stream):
    digest = hashlib.sha256()
    count = 0
    while True:
        chunk = stream.read(CHUNK_SIZE)
        if not chunk:
            break
        digest.update(chunk)
        count += len(chunk)
    return digest.hexdigest(), count


def regular_open(path):
    # O_NOFOLLOW also protects the final component if a source changes after scan.
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    stream = os.fdopen(fd, "rb")
    if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
        stream.close()
        raise ValueError("Result packaging: nonregular file: " + str(path))
    return stream


def file_metadata(path):
    with regular_open(path) as stream:
        before = os.fstat(stream.fileno())
        checksum, size = sha256_stream(stream)
        after = os.fstat(stream.fileno())
    require((before.st_size, before.st_mtime_ns, before.st_ctime_ns) ==
            (after.st_size, after.st_mtime_ns, after.st_ctime_ns) and size == before.st_size,
            "file changed while hashing: " + str(path))
    return {"bytes": size, "sha256": checksum}


def unique_object(pairs):
    value = {}
    for key, item in pairs:
        require(key not in value, "duplicate JSON object key: " + key)
        value[key] = item
    return value


def read_json(path):
    with regular_open(path) as stream:
        return json.load(stream, object_pairs_hook=unique_object)


def inventory(run_dir):
    require(run_dir.is_dir() and not run_dir.is_symlink(), "run directory is absent or symbolic")
    files = {}
    for directory, names, filenames in os.walk(run_dir, followlinks=False):
        names.sort()
        filenames.sort()
        for name in names:
            child = Path(directory) / name
            safe_relative(child.relative_to(run_dir).as_posix())
            require(stat.S_ISDIR(child.lstat().st_mode), "symbolic or non-directory entry: " + str(child))
        for name in filenames:
            child = Path(directory) / name
            relative = child.relative_to(run_dir).as_posix()
            safe_relative(relative)
            require(stat.S_ISREG(child.lstat().st_mode), "symbolic or nonregular entry: " + relative)
            require(name != "batch_status.json.tmp", "unfinished batch-status temporary file is present")
            files[relative] = file_metadata(child)
    return dict(sorted(files.items()))


def validated_inventory(run_dir):
    files = inventory(run_dir)
    require("batch_status.json" in files and "result_manifest.json" in files,
            "completed run status and result manifest are required")
    status = read_json(run_dir / "batch_status.json")
    require(isinstance(status, dict) and status.get("status") == "completed", "batch_status.json is not completed")
    manifest = read_json(run_dir / "result_manifest.json")
    require(isinstance(manifest, dict), "result_manifest.json must be a path-to-SHA256 object")
    for relative, checksum in manifest.items():
        path = safe_relative(relative)
        require(path.name not in MANIFEST_EXCLUDED_NAMES, "result manifest contains an excluded file")
        require(isinstance(checksum, str) and re.fullmatch(r"[0-9a-f]{64}", checksum), "invalid result manifest SHA256")
    actual = {relative: metadata["sha256"] for relative, metadata in files.items()
              if PurePosixPath(relative).name not in MANIFEST_EXCLUDED_NAMES}
    require(actual == manifest, "exact result-manifest validation failed; files are missing, extra, or changed")
    return files


def group_members(run_id, files):
    names = [run_id + "-core.tar.gz", run_id + "-calibration-traces.tar.gz"]
    names += [run_id + "-main-" + method + "-traces.tar.gz" for method in METHODS]
    groups = {name: [] for name in names}
    for relative in files:
        parts = PurePosixPath(relative).parts
        if "traces" not in parts:
            name = names[0]
        else:
            require(len(parts) >= 4 and parts[0] in ("calibration", "main") and parts[1] == "traces"
                    and parts[2] in METHODS and "traces" not in parts[2:],
                    "unexpected traces-directory location: " + relative)
            name = names[1] if parts[0] == "calibration" else run_id + "-main-" + parts[2] + "-traces.tar.gz"
        groups[name].append(relative)
    require(all(groups.values()), "each of the seven archive groups must contain files")
    flattened = [relative for members in groups.values() for relative in members]
    require(len(flattened) == len(set(flattened)) == len(files) and set(flattened) == set(files),
            "archive partition is not disjoint and complete")
    return groups


def write_archive(destination, run_dir, run_id, members, files):
    with destination.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=1, mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w|", format=tarfile.PAX_FORMAT) as archive:
                for relative in members:
                    info = tarfile.TarInfo("runs/" + run_id + "/" + relative)
                    info.size = files[relative]["bytes"]
                    info.mode = 0o644
                    info.uid = info.gid = 0
                    info.uname = info.gname = ""
                    info.mtime = 0
                    info.type = tarfile.REGTYPE
                    info.pax_headers = {}
                    with regular_open(run_dir / relative) as source:
                        require(os.fstat(source.fileno()).st_size == info.size, "source size changed before archive write")
                        archive.addfile(info, source)


def verify_archive(path, run_id, members, files):
    expected = {"runs/" + run_id + "/" + relative: files[relative] for relative in members}
    observed = []
    seen = set()
    # Streaming avoids caching TarInfo for every member and never extracts files.
    with tarfile.open(path, mode="r|gz") as archive:
        for member in archive:
            safe_relative(member.name)
            require(member.isreg() and not member.issym() and not member.islnk(), "archive has a nonregular member")
            require(member.name in expected and member.name not in seen, "archive member is unexpected or duplicated")
            require(member.mode == 0o644 and member.uid == member.gid == 0
                    and member.uname == member.gname == "" and member.mtime == 0,
                    "archive metadata is not normalized")
            source = archive.extractfile(member)
            require(source is not None, "archive member has no readable payload")
            with source:
                checksum, count = sha256_stream(source)
            require({"bytes": count, "sha256": checksum} == expected[member.name]
                    and member.size == count, "archive payload differs from source: " + member.name)
            seen.add(member.name)
            observed.append({"path": member.name, "bytes": count, "sha256": checksum})
    require(seen == set(expected), "archive is missing source files")
    require([item["path"] for item in observed] == list(expected), "archive member order is nondeterministic")
    return observed


def package(run_dir, output_dir, manifest_output):
    run_dir, output_dir, manifest_output = map(checked_absolute, (run_dir, output_dir, manifest_output))
    run_id = run_dir.name
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", run_id), "unsafe run ID")
    for destination in (output_dir, manifest_output):
        require(destination != run_dir and run_dir not in destination.parents, "outputs must be outside the source run")
    files = validated_inventory(run_dir)
    groups = group_members(run_id, files)
    require(manifest_output not in [output_dir / name for name in groups], "manifest path collides with an archive")
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_output.parent.mkdir(parents=True, exist_ok=True)
    assets = []
    for name, members in groups.items():
        destination = output_dir / name
        require(not destination.is_symlink(), "existing archive is a symbolic link")
        handle, temporary_name = tempfile.mkstemp(prefix="." + name + ".", suffix=".tmp", dir=output_dir)
        os.close(handle)
        temporary = Path(temporary_name)
        try:
            write_archive(temporary, run_dir, run_id, members, files)
            archive_members = verify_archive(temporary, run_id, members, files)
            metadata = file_metadata(temporary)
            if destination.exists():
                require(file_metadata(destination) == metadata, "existing archive differs; refusing to overwrite: " + name)
            else:
                temporary.replace(destination)
            assets.append({"name": name, **metadata, "file_count": len(archive_members), "archive_members": archive_members})
        finally:
            temporary.unlink(missing_ok=True)
    # Rehash all source files after writing: catches additions, removals and edits,
    # including the files deliberately excluded by the original result manifest.
    require(validated_inventory(run_dir) == files, "source run changed during packaging")
    packed = [item["path"] for asset in assets for item in asset["archive_members"]]
    expected = {"runs/" + run_id + "/" + relative for relative in files}
    require(len(packed) == len(set(packed)) == len(files) and set(packed) == expected,
            "verified archives do not cover the source files exactly once")
    release = {
        "schema_version": 1, "status": "passed", "run_id": run_id,
        "tag": "experiment-" + run_id, "archive_root": "runs/" + run_id,
        "experiment_status": "completed", "result_manifest_sha256": files["result_manifest.json"]["sha256"],
        "source_file_count": len(files), "source_payload_bytes": sum(item["bytes"] for item in files.values()),
        "coverage": "Every source file appears exactly once, including .lock if present, batch_status.json and result_manifest.json.",
        "packaging": {"format": "POSIX pax tar inside gzip", "gzip_compresslevel": 1, "gzip_mtime": 0,
                      "file_mtime": 0, "file_mode": "0644", "uid": 0, "gid": 0, "owner_names": "", "member_order": "lexicographic source-relative path"},
        "limitations": [
            "Passed means byte-preserving packaging and exact source-manifest validation; it is not an independent scientific-result audit.",
            "The source manifest excludes status, lock and manifest filenames; this release separately hashes and includes their observed bytes.",
            "File payloads are retained exactly. Original file timestamps, permissions, owners and empty directories are not preserved.",
            "This tool does not assess human answer correctness or prove failure causes from retained-token positions.",
            "Gzip output is deterministic for the same source bytes and Python/zlib compressor implementation."
        ],
        "assets": assets,
    }
    encoded = (json.dumps(release, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    require(not manifest_output.is_symlink(), "manifest output is a symbolic link")
    if manifest_output.exists():
        require(manifest_output.read_bytes() == encoded, "existing release manifest differs; refusing to overwrite")
    else:
        handle, temporary_name = tempfile.mkstemp(prefix="." + manifest_output.name + ".", suffix=".tmp", dir=manifest_output.parent)
        try:
            with os.fdopen(handle, "wb") as stream:
                stream.write(encoded)
            Path(temporary_name).replace(manifest_output)
        finally:
            Path(temporary_name).unlink(missing_ok=True)
    return release


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest-output", type=Path, required=True)
    args = parser.parse_args()
    release = package(args.run_dir, args.output_dir, args.manifest_output)
    print(json.dumps({"status": release["status"], "run_id": release["run_id"],
                      "asset_count": len(release["assets"]), "source_file_count": release["source_file_count"],
                      "archive_bytes": sum(asset["bytes"] for asset in release["assets"]),
                      "manifest_output": str(args.manifest_output)}))


if __name__ == "__main__":
    main()
