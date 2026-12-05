#!/usr/bin/env python3
"""Verify the frozen deployment and submit Experiment A once on ICE."""
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def main():
    cfg = json.loads((ROOT / 'experiment_a/config.json').read_text())
    run_id = cfg['experiment_a']['run_id']
    target = ROOT / 'ice/deployments'
    target.mkdir(parents=True, exist_ok=True)
    receipt = target / (run_id + '_submission.json')
    intent = target / (run_id + '_submission_intent.json')
    with (target / (run_id + '.submit.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if receipt.exists():
            print(receipt.read_text())
            return 0
        if intent.exists():
            raise RuntimeError('Submission intent exists without receipt: reconcile sacct/squeue before any retry')
        manifest_path = ROOT / 'experiment_a/source_manifest.json'
        manifest = json.loads(manifest_path.read_text())
        for rel, digest in manifest['files'].items():
            path = Path(rel)
            if path.is_absolute() or '..' in path.parts or sha(ROOT / path) != digest:
                raise RuntimeError('Frozen deployment hash mismatch: ' + rel)
        queue = subprocess.check_output(['squeue', '--me', '--noheader', '--format=%i|%j|%T|%R'], text=True)
        if any(line.split('|')[1] == run_id for line in queue.splitlines() if '|' in line):
            raise RuntimeError('Same experiment is already queued; do not submit twice')
        run = ROOT / 'runs' / run_id
        if (run / 'batch_status.json').exists() or (run / 'records').exists():
            raise RuntimeError('Run already has execution state; explicit checkpoint reconciliation required')
        old = '/storage/ice1/8/5/tkawashima3/bdsa-kv-pilot-v3'
        exports = ','.join(['ALL', 'BDSA_PROJECT_ROOT=' + str(ROOT),
                           'BDSA_EXPERIMENT_ID=' + run_id,
                           'BDSA_VENV=' + old + '/.venv-ice',
                           'BDSA_MODEL_PATH=' + old + '/models/llama3-8b-instruct'])
        command = ['sbatch', '--parsable', '--job-name=' + run_id, '--chdir=' + str(ROOT),
                   '--output=' + str(ROOT / 'ice/logs' / (run_id + '_%j.out')),
                   '--error=' + str(ROOT / 'ice/logs' / (run_id + '_%j.err')),
                   '--export=' + exports, str(ROOT / 'experiment_a/experiment_a.sbatch')]
        payload = {'run_id': run_id, 'source_manifest_sha256': sha(manifest_path),
                   'config_sha256': sha(ROOT / 'experiment_a/config.json'),
                   'requested_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                   'queue_before_submission': queue.splitlines(), 'command': command,
                   'authorization': 'User requested Experiment A on ICE directly as the main experiment.',
                   'scope': 'New results only; no Experiment B, interventions, old answer reuse, or GitHub publication.'}
        write(intent, payload)
        result = subprocess.run(command, text=True, capture_output=True)
        payload.update(return_code=result.returncode, stdout=result.stdout.strip(), stderr=result.stderr.strip())
        if result.returncode:
            write(target / (run_id + '_submission_error.json'), payload)
            raise RuntimeError('sbatch failed; submission error retained and intent blocks duplicate retries')
        job = result.stdout.strip().split(';')[0]
        if not job.isdigit():
            write(target / (run_id + '_submission_unparsed.json'), payload)
            raise RuntimeError('Unrecognized job receipt; reconcile before retry')
        payload['job_id'] = job
        write(receipt, payload)
        print(json.dumps({'run_id': run_id, 'job_id': job, 'receipt': str(receipt)}, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
