"""Full-resolution moving speed-by-frequency relative-IOU heatmaps.

This uses the paper's 81-point frequency resolution and 120 moving speeds.
Each cell is one atomic checkpoint containing five seeds, both directions and
the paired CE-off/radius-7/radius-13 IOUs (30 full simulations per cell).
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from moving_experiment import _atomic_json, base_config
from moving_model import MovingConfig, simulate_moving


FREQUENCIES = np.linspace(2.0, 200.0, 81)
SPEEDS_Q = np.linspace(0.25, 2.0, 120)
REGIMES = ('ideal', 'noisy')
CE_LABELS = ('off', 'ce7', 'ce13')
SEEDS = tuple(range(5))
DIRECTIONS = (-1, 1)
DESIGN_VERSION = 1


def _revision():
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], text=True,
            stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.SubprocessError):
        return 'unknown'


def cell_specs():
    return [(regime, i, j, float(frequency), float(speed_q))
            for regime in REGIMES
            for i, frequency in enumerate(FREQUENCIES)
            for j, speed_q in enumerate(SPEEDS_Q)]


def design_digest():
    payload = {
        'version': DESIGN_VERSION, 'frequencies': FREQUENCIES.tolist(),
        'speeds_q': SPEEDS_Q.tolist(), 'regimes': REGIMES,
        'ce_labels': CE_LABELS, 'seeds': SEEDS, 'directions': DIRECTIONS,
        'N': 4000, 'stimulus_width': 260, 'margin': 500,
    }
    return hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()[:12]


def cell_id(spec, digest=None):
    regime, i, j, _, _ = spec
    digest = digest or design_digest()
    return f'{regime}_f{i:02d}_s{j:03d}_h{digest}'


def _valid_cell(path, identifier):
    try:
        with np.load(path, allow_pickle=False) as data:
            return (str(data['cell_id']) == identifier
                    and data['mean_iou'].shape == (2, 5, 3)
                    and np.all(np.isfinite(data['mean_iou'])))
    except Exception:
        return False


def _cell_worker(spec, directory, digest):
    regime, i, j, frequency, speed_q = spec
    identifier = cell_id(spec, digest)
    destination = Path(directory) / f'{identifier}.npz'
    started = time.monotonic()
    try:
        scores = np.empty((2, 5, 3), np.float64)
        actual_q = np.empty((2, 5, 3), np.float64)
        for d, direction in enumerate(DIRECTIONS):
            for s, seed in enumerate(SEEDS):
                for c, ce_label in enumerate(CE_LABELS):
                    spec_run = base_config(
                        regime, speed_q, direction, ce_label, seed, N=4000)
                    spec_run['config']['frequency'] = frequency
                    result = simulate_moving(
                        MovingConfig(**spec_run['config']),
                        include_provenance=False)
                    scores[d, s, c] = float(np.nanmean(
                        result['cycle_metrics'][:, 0]))
                    actual_q[d, s, c] = result['metadata']['actual_q']
        temporary = destination.with_name(
            destination.name + f'.{os.getpid()}.tmp')
        with temporary.open('xb') as stream:
            np.savez_compressed(
                stream, cell_id=np.array(identifier), regime=np.array(regime),
                frequency_hz=np.array(frequency), speed_q=np.array(speed_q),
                actual_q=actual_q, mean_iou=scores,
                ce_labels=np.array(CE_LABELS), seeds=np.array(SEEDS),
                directions=np.array(DIRECTIONS))
        os.replace(temporary, destination)
        return {'cell_id': identifier, 'status': 'complete',
                'elapsed_seconds': time.monotonic() - started,
                'path': str(destination)}
    except Exception as error:
        return {'cell_id': identifier, 'status': 'failed',
                'elapsed_seconds': time.monotonic() - started,
                'error': repr(error)}


def _save_manifest(path, specs, records, jobs, digest, revision):
    identifiers = [cell_id(spec, digest) for spec in specs]
    ordered = [records.get(identifier, {
        'cell_id': identifier, 'status': 'pending'}) for identifier in identifiers]
    counts = {status: sum(x['status'] == status for x in ordered)
              for status in ('complete', 'failed', 'pending')}
    _atomic_json(path, {
        'experiment': 'moving_speed_frequency_heatmap_full',
        'design_version': DESIGN_VERSION, 'design_digest': digest,
        'source_revision_at_launch': revision,
        'expected_cells': len(specs), 'simulations_per_cell': 30,
        'expected_simulations': len(specs) * 30, 'jobs': jobs,
        'frequencies_hz': FREQUENCIES.tolist(),
        'speeds_q': SPEEDS_Q.tolist(), 'counts': counts, 'records': ordered,
    })


def run_sweep(output, jobs):
    specs = cell_specs()
    digest = design_digest()
    revision = _revision()
    cells = output / 'cells'
    cells.mkdir(parents=True, exist_ok=True)
    manifest = output / 'manifest.json'
    records, pending = {}, []
    for spec in specs:
        identifier = cell_id(spec, digest)
        path = cells / f'{identifier}.npz'
        if path.exists() and _valid_cell(path, identifier):
            records[identifier] = {'cell_id': identifier, 'status': 'complete',
                                   'path': str(path), 'reused': True}
        else:
            pending.append(spec)
    _save_manifest(manifest, specs, records, jobs, digest, revision)
    print(f'Full heatmap: {len(specs)} cells, '
          f'{len(specs) - len(pending)} complete, {len(pending)} pending; '
          f'{len(specs) * 30} total simulations', flush=True)
    if not pending:
        return
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=jobs) as executor:
        futures = {executor.submit(
            _cell_worker, spec, str(cells), digest): cell_id(spec, digest)
            for spec in pending}
        for count, future in enumerate(as_completed(futures), 1):
            record = future.result()
            records[record['cell_id']] = record
            if count % 25 == 0 or count == len(pending):
                _save_manifest(
                    manifest, specs, records, jobs, digest, revision)
                print(f'{count}/{len(pending)} cells finished; '
                      f'last={record["status"]}; '
                      f'elapsed={time.monotonic() - started:.1f}s', flush=True)
    _save_manifest(manifest, specs, records, jobs, digest, revision)


def aggregate(output):
    digest = design_digest()
    matrices = {(regime, ce): np.full(
        (len(SPEEDS_Q), len(FREQUENCIES)), np.nan)
        for regime in REGIMES for ce in ('ce7', 'ce13')}
    rows = []
    for spec in cell_specs():
        regime, i, j, frequency, speed_q = spec
        path = output / 'cells' / f'{cell_id(spec, digest)}.npz'
        if not _valid_cell(path, cell_id(spec, digest)):
            raise RuntimeError(f'missing or invalid cell: {path}')
        with np.load(path, allow_pickle=False) as data:
            scores = data['mean_iou']
            actual_q = data['actual_q']
        for c, ce_label in enumerate(('ce7', 'ce13'), start=1):
            deltas = (scores[:, :, c] - scores[:, :, 0]).ravel()
            mean = float(np.mean(deltas))
            matrices[(regime, ce_label)][j, i] = mean
            rows.append({
                'regime': regime, 'ce_label': ce_label,
                'speed_q': speed_q, 'frequency_hz': frequency,
                'mean_actual_q': float(np.mean(actual_q[:, :, c])),
                'n_paired_runs': len(deltas),
                'mean_delta_iou': mean,
                'sd_delta_iou': float(np.std(deltas, ddof=1)),
            })
    with (output / 'relative_iou_heatmap_full.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(
        output / 'relative_iou_heatmap_full.npz',
        frequencies_hz=FREQUENCIES, speeds_q=SPEEDS_Q,
        ideal_ce7=matrices[('ideal', 'ce7')],
        ideal_ce13=matrices[('ideal', 'ce13')],
        noisy_ce7=matrices[('noisy', 'ce7')],
        noisy_ce13=matrices[('noisy', 'ce13')])
    return matrices


def _rgb(value, limit):
    x = max(-1.0, min(1.0, value / limit))
    if x < 0:
        t = 1 + x
        return round(35 + 220*t), round(85 + 170*t), 255
    return 255, round(255 - 190*x), round(255 - 190*x)


def write_svg(output, matrices, ce_label=None):
    selected = [(key, matrix) for key, matrix in matrices.items()
                if ce_label is None or key[1] == ce_label]
    columns = 2
    rows = math.ceil(len(selected) / columns)
    panel_w, panel_h = 820, 560
    width, height = 1800, 110 + rows * 650
    limit = max(max(abs(float(np.min(x))), abs(float(np.max(x))))
                for _, x in selected)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,sans-serif;fill:#222}'
        '.title{font-size:28px;font-weight:bold}.panel{font-size:20px;font-weight:bold}'
        '.axis{font-size:14px}</style>',
        '<text x="900" y="38" text-anchor="middle" class="title">'
        'Full-resolution relative spatial IOU: CE − CE off</text>',
        '<text x="900" y="66" text-anchor="middle" class="axis">'
        '81 frequencies × 120 moving speeds; N=4,000; five seeds; both directions</text>',
    ]
    for p, (key, matrix) in enumerate(selected):
        row, col = divmod(p, columns)
        ox, oy = 115 + col * 880, 120 + row * 650
        cw, ch = panel_w / len(FREQUENCIES), panel_h / len(SPEEDS_Q)
        title = f'{key[0].title()} input — CE radius {key[1][2:]}'
        parts.append(f'<text x="{ox + panel_w/2}" y="{oy - 18}" '
                     f'text-anchor="middle" class="panel">{title}</text>')
        for i in range(len(SPEEDS_Q)):
            y = oy + (len(SPEEDS_Q) - 1 - i) * ch
            for j in range(len(FREQUENCIES)):
                r, g, b = _rgb(matrix[i, j], limit)
                parts.append(f'<rect x="{ox + j*cw:.2f}" y="{y:.2f}" '
                             f'width="{cw + .15:.2f}" height="{ch + .15:.2f}" '
                             f'fill="rgb({r},{g},{b})"/>')
        parts.append(f'<rect x="{ox}" y="{oy}" width="{panel_w}" '
                     f'height="{panel_h}" fill="none" stroke="#222"/>')
        for value in (2, 50, 100, 150, 200):
            x = ox + (value - 2) / 198 * panel_w
            parts.append(f'<text x="{x}" y="{oy + panel_h + 21}" '
                         f'text-anchor="middle" class="axis">{value}</text>')
        for value in (.25, .5, 1, 1.5, 2):
            y = oy + panel_h - (value - .25) / 1.75 * panel_h
            parts.append(f'<text x="{ox - 9}" y="{y + 5}" '
                         f'text-anchor="end" class="axis">{value:g}</text>')
        parts.append(f'<text x="{ox + panel_w/2}" y="{oy + panel_h + 47}" '
                     f'text-anchor="middle" class="axis">Frequency (Hz)</text>')
        parts.append(f'<text x="{ox - 67}" y="{oy + panel_h/2}" '
                     f'text-anchor="middle" class="axis" '
                     f'transform="rotate(-90 {ox - 67} {oy + panel_h/2})">'
                     f'Target speed q</text>')
    bar_w, bar_h = 700, 20
    bar_x, bar_y = 550, height - 58
    for k in range(200):
        value = -limit + 2*limit*k/199
        r, g, b = _rgb(value, limit)
        parts.append(f'<rect x="{bar_x + k*bar_w/200:.2f}" y="{bar_y}" '
                     f'width="{bar_w/200 + .2:.2f}" height="{bar_h}" '
                     f'fill="rgb({r},{g},{b})"/>')
    parts.extend([
        f'<text x="{bar_x}" y="{bar_y + 40}" text-anchor="middle" '
        f'class="axis">−{limit:.3f}</text>',
        f'<text x="{bar_x + bar_w/2}" y="{bar_y + 40}" '
        f'text-anchor="middle" class="axis">0</text>',
        f'<text x="{bar_x + bar_w}" y="{bar_y + 40}" '
        f'text-anchor="middle" class="axis">+{limit:.3f}</text>', '</svg>'])
    suffix = 'all' if ce_label is None else ce_label
    path = output / f'relative_iou_heatmaps_full_{suffix}.svg'
    path.write_text('\n'.join(parts))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=Path('results/moving_heatmaps_full'))
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--summarize-only', action='store_true')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.summarize_only:
        run_sweep(args.output, args.jobs)
    matrices = aggregate(args.output)
    for label in (None, 'ce7', 'ce13'):
        print(f'Wrote {write_svg(args.output, matrices, label)}')


if __name__ == '__main__':
    main()
