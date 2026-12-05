#!/usr/bin/env python3
"""Verify the new publication, preserved archive and optional complete run/bundle."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def check_files(root, files):
    for name, expected in files.items():
        rel = Path(name)
        assert not rel.is_absolute() and '..' not in rel.parts, name
        p = root / rel
        assert p.is_file() and digest(p) == expected, 'Missing or changed: ' + str(p)
    return len(files)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path)
    p.add_argument('--bundle', type=Path)
    args = p.parse_args()
    current = json.loads((ROOT / 'CURRENT_MANIFEST.json').read_text())
    n = check_files(ROOT, current['files'])
    archived = json.loads((ROOT / 'old/ARCHIVE_MANIFEST.json').read_text())
    old_n = check_files(ROOT / 'old', archived['sha256'])
    info = {'current_files_verified': n, 'archived_files_verified': old_n}
    original = json.loads((ROOT / 'experiment_a/provenance/artifact_hashes.json').read_text())
    if args.run_dir:
        assert json.loads((args.run_dir / 'artifact_hashes.json').read_text()) == original
        info['original_run_files_verified'] = check_files(args.run_dir, original)
    if args.bundle:
        spec = json.loads((ROOT / 'experiment_a/ARTIFACT_BUNDLE.json').read_text())
        assert args.bundle.stat().st_size == spec['bytes'] and digest(args.bundle) == spec['sha256'], 'Bundle hash/size mismatch'
        count = 0
        with tarfile.open(args.bundle, 'r:gz') as archive:
            prefix = 'runs/' + spec['run_id'] + '/'
            for member in archive:
                if member.name.startswith(prefix) and member.name[len(prefix):] in original:
                    assert member.isfile(), member.name
                    stream = archive.extractfile(member)
                    h = hashlib.sha256()
                    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                        h.update(chunk)
                    assert h.hexdigest() == original[member.name[len(prefix):]], member.name
                    count += 1
        assert count == len(original), 'Incomplete run in bundle'
        info['bundle_run_files_verified'] = count
    print(json.dumps({'status': 'passed', **info}, indent=2))


if __name__ == '__main__':
    main()
