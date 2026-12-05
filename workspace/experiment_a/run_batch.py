#!/usr/bin/env python3
"""Run the newly authorized Experiment A in one Slurm allocation."""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def stamp():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def immutable(path, value):
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f'Frozen value differs: {path}')
    else:
        save(path, value)


def choose_repetitions(series, rule):
    if not series:
        raise ValueError('No repetition probes')
    cvs = []
    for key, values in sorted(series.items()):
        if len(values) != rule['probe_repetitions'] or any(not math.isfinite(x) or x <= 0 for x in values):
            raise ValueError(f'Incomplete/invalid probe: {key}')
        cvs.append(statistics.stdev(values) / statistics.mean(values))
    p90 = sorted(cvs)[max(0, math.ceil(.9 * len(cvs)) - 1)]
    reps = rule['r_if_p90_cv_le_0_05'] if p90 <= .05 else rule['r_otherwise']
    return {'repetitions': reps, 'p90_cv': p90, 'probe_condition_count': len(cvs),
            'rule': rule, 'interpretation': 'Prospective operational repetition rule, not a confidence guarantee or professor-specified count.',
            'probe_host_generation_ms': series}


def record_path(run, kind, method, rep, identity):
    return run / 'records' / kind / method / f'rep_{rep:02d}' / f'{identity}.json'


def freeze_sources(run, source_manifest):
    manifest = json.loads(source_manifest.read_text())
    for name, expected in manifest['files'].items():
        rel = Path(name)
        if rel.is_absolute() or '..' in rel.parts or digest(ROOT / rel) != expected:
            raise ValueError('Source integrity failure: ' + name)
        target = run / 'sources' / rel
        if target.exists():
            if digest(target) != expected:
                raise ValueError('Archived source differs: ' + name)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / rel, target)
    immutable(run / 'source_manifest.json', manifest)
    return digest(source_manifest)


def run_main(args):
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('GPU work must run in Slurm, never on a login node or local computer')
    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(args.config.read_text())
    run_id = cfg['experiment_a']['run_id']
    if run.name != run_id:
        raise ValueError('Run ID mismatch')
    methods = cfg['execution']['method_order']
    state = {'run_id': run_id, 'job_id': os.environ['SLURM_JOB_ID'], 'started_at': stamp(),
             'status': 'running', 'phase': 'initializing', 'human_review': 'pending'}

    def status(phase, **extra):
        state.update(phase=phase, updated_at=stamp(), **extra)
        save(run / 'batch_status.json', state)
        print(json.dumps({k: state[k] for k in ('run_id', 'job_id', 'status', 'phase', 'updated_at')}), flush=True)

    def command(label, argv):
        status(label)
        logs = run / 'batch_logs'
        logs.mkdir(exist_ok=True)
        suffix = f'{time.time_ns()}'
        out = logs / f'{label}_{suffix}.out'
        err = logs / f'{label}_{suffix}.err'
        started = stamp()
        with out.open('w') as o, err.open('w') as e:
            result = subprocess.run([str(x) for x in argv], cwd=ROOT, stdout=o, stderr=e)
        save(logs / f'{label}_{suffix}.receipt.json', {'argv': [str(x) for x in argv],
              'started_at': started, 'ended_at': stamp(), 'exit_code': result.returncode,
              'stdout': out.relative_to(run).as_posix(), 'stderr': err.relative_to(run).as_posix()})
        if result.returncode:
            raise RuntimeError(f'{label} failed with exit {result.returncode}; see {err.relative_to(run)}')

    def worker(kind, method, rep=0, ids=None):
        argv = [sys.executable, ROOT / 'experiment_a/run_worker.py', '--config', args.config,
                '--model-path', args.model_path, '--run-dir', run, '--method', method,
                '--kind', kind, '--repetition', str(rep)]
        if ids:
            argv += ['--ids', ','.join(ids)]
        command(f'{kind}_{method}_{rep:02d}', argv)

    with (run / '.batch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            source_hash = freeze_sources(run, ROOT / 'experiment_a/source_manifest.json')
            immutable(run / 'experiment_identity.json', {'run_id': run_id, 'config_sha256': digest(args.config),
                      'source_manifest_sha256': source_hash, 'new_results_only': True})
            command('prepare_inputs', [sys.executable, ROOT / 'experiment_a/prepare_inputs.py', '--config', args.config,
                    '--data-dir', args.data_dir, '--model-path', args.model_path, '--run-dir', run,
                    '--archive-path', args.data_dir / 'data.zip'])
            rows = [json.loads(line) for line in (run / 'inputs.jsonl').read_text().splitlines() if line.strip()]
            if len(rows) != 50 or len({r['id'] for r in rows}) != 50:
                raise ValueError('Input selection is not exactly 50 unique inputs')
            # Verify trusted weights in the allocation; no model download or old answer access.
            sys.path.insert(0, str(ROOT))
            import run_pilot as pilot
            prep = json.loads((run / 'preparation.json').read_text())
            status('verify_weights')
            weights = pilot.validate_weights(args.model_path, ROOT / 'model_weights_manifest.json', cfg, prep)
            immutable(run / 'weight_verification.json', weights)
            probe_ids = [max([r for r in rows if r['task'] == task], key=lambda r: (r['input_token_count'], r['id']))['id']
                         for task in cfg['experiment_a']['tasks']]
            schedule = {'probe_ids': probe_ids,
                        'reference_method_order': methods,
                        'trace_method_order': methods[2:] + methods[:2],
                        'timing_method_order_rule': 'cyclic rotation by round index',
                        'timing_input_order_rule': 'SHA256 of run_id/kind/repetition/input_id, same for all methods'}
            immutable(run / 'schedule.json', schedule)

            # The main batch proceeds automatically; these are gates inside this job.
            for method in methods:
                worker('reference', method)
            invalid_budget = []
            for method in methods:
                for row in rows:
                    record = json.loads(record_path(run, 'reference', method, 0, row['id']).read_text())
                    if record.get('status') in ('budget_failed', 'integrity_failed'):
                        invalid_budget.append([method, row['id'], record.get('error')])
            if invalid_budget:
                save(run / 'reference_gate_failures.json', invalid_budget)
                raise RuntimeError('Reference integrity/capacity gate failed; selected inputs are retained')
            status('reference_complete', reference_conditions=250)

            decision_path = run / 'repetition_decision.json'
            if not decision_path.exists():
                rule = cfg['experiment_a']['repetition_rule']
                for rep in range(rule['probe_repetitions']):
                    order = methods[rep % len(methods):] + methods[:rep % len(methods)]
                    for method in order:
                        worker('probe', method, rep, probe_ids)
                series = {}
                for method in methods:
                    for identity in probe_ids:
                        values = []
                        for rep in range(rule['probe_repetitions']):
                            rec = json.loads(record_path(run, 'probe', method, rep, identity).read_text())
                            if rec.get('status') != 'ok':
                                raise RuntimeError(f'Probe failed: {method}/{identity}/{rep}')
                            values.append(rec['result']['timing']['host_generation_ms'])
                        series[f'{method}/{identity}'] = values
                decision = choose_repetitions(series, rule)
                decision.update(decided_at=stamp(), source_manifest_sha256=source_hash)
                immutable(decision_path, decision)
            decision = json.loads(decision_path.read_text())
            if decision['source_manifest_sha256'] != source_hash:
                raise ValueError('R decision source mismatch')
            repetitions = decision['repetitions']
            status('repetitions_fixed', repetitions=repetitions)

            for method in schedule['trace_method_order']:
                worker('trace', method)
            status('diagnostics_complete')
            for rep in range(repetitions):
                order = methods[rep % len(methods):] + methods[:rep % len(methods)]
                for method in order:
                    worker('timing', method, rep)
            status('generation_complete')
            command('analyze', [args.score_python, ROOT / 'experiment_a/analyze.py', '--config', args.config, '--run-dir', run])
            report = json.loads((run / 'audits/audit.json').read_text())
            status('complete', status='completed', completed_at=stamp(), audit_summary=report,
                   human_review='pending; no human correctness or causal conclusions have been asserted')
            save(run / 'artifact_hashes.json', {p.relative_to(run).as_posix(): digest(p) for p in sorted(run.rglob('*'))
                 if p.is_file() and p.name not in ('.batch.lock', 'artifact_hashes.json') and not p.name.endswith('.tmp')})
        except BaseException as error:
            status(state.get('phase', 'unknown'), status='failed', failed_at=stamp(), error_type=type(error).__name__, error=str(error))
            raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=ROOT / 'experiment_a/config.json')
    p.add_argument('--model-path', type=Path, required=True)
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--score-python', type=Path, required=True)
    run_main(p.parse_args())


if __name__ == '__main__':
    main()
