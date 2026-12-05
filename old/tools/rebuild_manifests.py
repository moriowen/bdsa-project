#!/usr/bin/env python3
"""Refresh the shared package inventories; no inference or model downloads."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
skip_parts = {'.git', '__pycache__', '.pytest_cache', '.venv', '.venv-ice'}
external_wheel_dirs = {'main/workspace/ice/provenance/wheels', 'pilot/workspace/ice/provenance/wheels'}

def payload(folder):
    for path in sorted(folder.rglob('*')):
        if path.is_file() and not any(part in skip_parts for part in path.relative_to(root).parts) and path.name != '.DS_Store' and path.suffix not in {'.pyc', '.pyo'} and not (path.suffix == '.whl' and path.relative_to(root).parent.as_posix() in external_wheel_dirs):
            yield path

def digest(path):
    raw = path.read_bytes()
    return len(raw), hashlib.sha256(raw).hexdigest()

def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False)+'\n')

main_files = []
for folder in [root/'main/workspace', root/'main/development_tests', root/'main/results']:
    for path in payload(folder):
        size, sha = digest(path)
        main_files.append({'destination': path.relative_to(root).as_posix(), 'bytes': size, 'sha256': sha})
save(root/'main/ARTIFACTS.json', {
    'schema_version': 2,
    'experiment_id': 'main_16mib_trace_20261103',
    'policy': 'Inventory of maintained sources, fixed inputs, new tracing-run core results and audits. Large retained-position traces are private Release assets listed in main/results/main_16mib_trace_20261103/RELEASE_ASSETS.json. Retired predictions, scores, reviews and logs remain withdrawn. Run files and sources snapshots preserve the executed bytes; maintained guides describe the current package.',
    'file_count': len(main_files), 'files': main_files,
})
pilot_files = []
for folder in [root/'pilot/workspace', root/'pilot/third_party']:
    for path in payload(folder):
        size, sha = digest(path)
        pilot_files.append({'destination': path.relative_to(root/'pilot').as_posix(), 'size_bytes': size, 'sha256': sha})
save(root/'pilot/ARTIFACTS.json', {
    'schema_version': 2,
    'description': 'Current historical pilot source/input inventory. Prior generated outputs, score tables, execution logs and result audits are withdrawn. English guides and usage notes have been maintained for the source-only package; this inventory describes current packaged bytes, not an immutable executed-run snapshot.',
    'source_workspace_label': 'KVCache_Pilot',
    'file_count': len(pilot_files), 'total_size_bytes': sum(x['size_bytes'] for x in pilot_files),
    'files': pilot_files,
    'excluded': ['Earlier experiment results, analyses, reviews, logs, deployment receipts and result archives (retained locally only)', '.git directories and caches', 'model weights and credentials', 'Binary wheels (private runtime-wheels-v1 Release instructions and hashes included)', 'The replacement main experiment and its outputs (outside the historical pilot folder)'],
})
manifest_path = root/'ARTIFACT_MANIFEST.json'
old = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
files = []
for path in payload(root):
    if path == manifest_path:
        continue
    size, sha = digest(path)
    files.append({'path': path.relative_to(root).as_posix(), 'bytes': size, 'sha256': sha})
now = datetime.now(timezone.utc).isoformat()
save(manifest_path, {
    'schema_version': 2,
    'created_at_utc': old.get('created_at_utc', now), 'updated_at_utc': now,
    'repository': 'Kawaislands/bdsa-project', 'visibility': 'private',
    'scope': 'English documentation, reproducible sources and fixed inputs, plus new tracing-run core results and audits. Retired generated results remain withdrawn. Excludes this inventory, Git internals, caches, external runtime wheels and large trace Release assets.',
    'experiment_id': 'main_16mib_trace_20261103',
    'external_runtime_assets': {'release_tag': 'runtime-wheels-v1', 'manifest': 'main/workspace/ice/provenance/wheels_manifest.json'},
    'external_result_assets': {'release_tag': 'experiment-main_16mib_trace_20261103', 'manifest': 'main/results/main_16mib_trace_20261103/RELEASE_ASSETS.json'},
    'files': files,
})
print(json.dumps({'root_files': len(files), 'main_source_files': len(main_files), 'pilot_source_files': len(pilot_files)}, indent=2))
