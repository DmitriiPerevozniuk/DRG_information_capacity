"""Launch checkpointed moving-stimulus simulations."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import resource
import time
import traceback

import numpy as np

from moving_model import MovingConfig, simulate_moving


def _number(value):
    return str(value).replace('.', 'p').replace('-', 'm')


def run_id(spec):
    c = spec['config']
    direction = {0: 'static', 1: 'right', -1: 'left'}[c['direction']]
    digest = hashlib.sha256(json.dumps(
        spec, sort_keys=True, separators=(',', ':')).encode()).hexdigest()[:10]
    return (f"N{c['N']}_w{c['stimulus_width']}_m{c['margin']}_"
            f"{spec['regime']}_q{_number(c['speed_q'])}_{direction}_"
            f"{spec['ce_label']}_seed{c['population_seed']}_h{digest}")


def base_config(regime, speed_q, direction, ce_label, seed, N=4000):
    if regime == 'ideal':
        recruitment, background_probability = 1.0, 0.05
    elif regime == 'noisy':
        recruitment, background_probability = 0.75, 0.25
    else:
        raise ValueError(regime)
    if ce_label == 'off':
        radius, g_ce = 0.0, 0.0
    elif ce_label == 'ce7':
        radius, g_ce = 7.0, 0.22
    elif ce_label == 'ce13':
        radius, g_ce = 13.0, 0.22
    else:
        raise ValueError(ce_label)
    width = 260
    margin = 500 if N >= 4000 else min(500, max(10, N // 10))
    config = MovingConfig(
        N=N, stimulus_width=width, margin=margin,
        speed_q=speed_q, direction=direction,
        recruitment_probability=recruitment,
        background_probability=background_probability,
        neighbor_radius=radius, g_ce=g_ce,
        population_seed=seed, stimulus_seed=10000 + seed)
    return {'regime': regime, 'ce_label': ce_label, 'config': asdict(config)}


def main_design(N=4000, seeds=range(5)):
    specs = []
    for regime in ('ideal', 'noisy'):
        for seed in seeds:
            for ce in ('off', 'ce7', 'ce13'):
                specs.append(base_config(regime, 0.0, 0, ce, seed, N))
                for q in (0.5, 1.0, 2.0):
                    for direction in (-1, 1):
                        specs.append(base_config(regime, q, direction, ce, seed, N))
    return specs


def pilot_design():
    specs = []
    for N in (400, 1000):
        for regime in ('ideal', 'noisy'):
            for ce in ('off', 'ce7', 'ce13'):
                specs.append(base_config(regime, 0.0, 0, ce, 0, N))
                for direction in (-1, 1):
                    specs.append(base_config(regime, 1.0, direction, ce, 0, N))
    return specs


def benchmark_design():
    return [base_config('noisy', 0.5, 1, 'ce13', 0, 4000)]


def _atomic_json(path, value):
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True))
    os.replace(temporary, path)


def _valid_result(path, expected_id):
    try:
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(str(data['metadata_json']))
            return (metadata['run_id'] == expected_id
                    and data['cycle_metrics'].ndim == 2
                    and len(data['cycle_metrics']) == metadata['cycles'])
    except Exception:
        return False


def _worker(spec, runs_directory):
    identifier = run_id(spec)
    destination = Path(runs_directory) / f'{identifier}.npz'
    started = time.monotonic()
    try:
        config = MovingConfig(**spec['config'])
        result = simulate_moving(config)
        metadata = result.pop('metadata')
        metadata.update({
            'run_id': identifier, 'regime': spec['regime'],
            'ce_label': spec['ce_label'], 'status': 'complete',
        })
        temporary = destination.with_name(
            destination.name + f'.{os.getpid()}.tmp')
        payload = {**result,
                   'metadata_json': np.array(json.dumps(metadata, default=str))}
        with temporary.open('xb') as stream:
            np.savez_compressed(stream, **payload)
        os.replace(temporary, destination)
        return {
            'run_id': identifier, 'status': 'complete',
            'elapsed_seconds': time.monotonic() - started,
            'max_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            'path': str(destination),
        }
    except Exception as error:
        return {
            'run_id': identifier, 'status': 'failed',
            'elapsed_seconds': time.monotonic() - started,
            'error': repr(error), 'traceback': traceback.format_exc(),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('pilot', 'benchmark', 'main'), required=True)
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--output', type=Path, default=Path('results/moving'))
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    specs = {'pilot': pilot_design, 'benchmark': benchmark_design,
             'main': main_design}[args.mode]()
    identifiers = [run_id(spec) for spec in specs]
    if len(identifiers) != len(set(identifiers)):
        raise RuntimeError('duplicate run IDs in design')
    print(f'{args.mode}: {len(specs)} expected runs; jobs={args.jobs}')
    if args.dry_run:
        for identifier in identifiers:
            print(identifier)
        return

    runs_directory = args.output / 'runs'
    runs_directory.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / f'manifest_{args.mode}.json'
    records = {}
    if manifest_path.exists():
        try:
            prior = json.loads(manifest_path.read_text())
            records = {record['run_id']: record for record in prior.get('records', [])}
        except Exception:
            records = {}
    pending = []
    for spec in specs:
        identifier = run_id(spec)
        path = runs_directory / f'{identifier}.npz'
        if path.exists() and _valid_result(path, identifier):
            records[identifier] = {'run_id': identifier, 'status': 'complete',
                                   'path': str(path), 'reused': True}
        else:
            pending.append(spec)

    def save_manifest():
        ordered = [records.get(identifier, {'run_id': identifier, 'status': 'pending'})
                   for identifier in identifiers]
        counts = {status: sum(r['status'] == status for r in ordered)
                  for status in ('complete', 'failed', 'pending')}
        _atomic_json(manifest_path, {
            'mode': args.mode, 'expected': len(specs), 'jobs': args.jobs,
            'counts': counts, 'records': ordered,
        })

    save_manifest()
    print(f'{len(specs) - len(pending)} complete; {len(pending)} pending')
    if not pending:
        return
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        futures = {executor.submit(_worker, spec, str(runs_directory)): run_id(spec)
                   for spec in pending}
        for count, future in enumerate(as_completed(futures), 1):
            record = future.result()
            records[record['run_id']] = record
            save_manifest()
            print(f"{count}/{len(pending)} {record['status']} "
                  f"{record['run_id']} ({record['elapsed_seconds']:.2f}s)", flush=True)
    save_manifest()
    print(f'Finished in {time.monotonic() - started:.2f}s; manifest={manifest_path}')


if __name__ == '__main__':
    main()
