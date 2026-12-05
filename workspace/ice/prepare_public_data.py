#!/usr/bin/env python3
"""Retrieve only the pinned public LongBench archive on ICE; never model weights."""
import hashlib
import json
from pathlib import Path
import sys
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
config = json.loads((ROOT / 'experiment_a/config.json').read_text())
data = ROOT / 'data'
data.mkdir(exist_ok=True)
archive = data / 'data.zip'
expected = config['experiment_a']['source_archive_sha256']
url = ('https://huggingface.co/datasets/zai-org/LongBench/resolve/'
       + config['sources']['dataset_revision'] + '/data.zip')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


if not archive.exists():
    partial = data / 'data.zip.partial'
    with urllib.request.urlopen(url, timeout=60) as response, partial.open('wb') as target:
        while True:
            chunk = response.read(8 * 1024 * 1024)
            if not chunk:
                break
            target.write(chunk)
    if sha(partial) != expected:
        raise RuntimeError('Public archive hash mismatch; partial retained')
    partial.replace(archive)
if sha(archive) != expected:
    raise RuntimeError('Public archive hash mismatch')
files = {}
with zipfile.ZipFile(archive) as zipped:
    for task in config['experiment_a']['tasks']:
        names = [n for n in zipped.namelist() if Path(n).name == task + '.jsonl']
        if len(names) != 1:
            raise ValueError(f'Ambiguous/missing public task: {task}')
        blob = zipped.read(names[0])
        target = data / (task + '.jsonl')
        if target.exists() and target.read_bytes() != blob:
            raise ValueError('Existing public dataset differs: ' + task)
        target.write_bytes(blob)
        files[target.name] = {'sha256': sha(target), 'bytes': len(blob), 'archive_member': names[0]}
(data / 'source_receipt.json').write_text(json.dumps({'url': url, 'archive_sha256': expected, 'files': files}, indent=2)+'\n')
print(json.dumps({'archive_sha256': expected, 'tasks': list(files)}, indent=2))
