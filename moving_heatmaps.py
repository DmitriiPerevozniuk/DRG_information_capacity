"""Run and plot the moving speed-by-frequency relative-IOU sweep.

Relative IOU follows the paper-map convention: mean IOU with CE minus mean IOU
with CE disabled in the paired population/stimulus run. The sweep retains the
main experiment's N=4,000, width=260, margin=500, two directions and five seeds.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import html
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from moving_experiment import (_atomic_json, _valid_result, _worker, base_config,
                               run_id)


# Nine representative rows from the paper's 81-point 2--200 Hz frequency grid.
FREQUENCIES = np.linspace(2.0, 200.0, 81)[::10]
SPEEDS_Q = np.arange(0.0, 2.01, 0.25)
CE_LABELS = ('off', 'ce7', 'ce13')
REGIMES = ('ideal', 'noisy')


def heatmap_design(seeds=range(5)):
    specs = []
    for regime in REGIMES:
        for frequency in FREQUENCIES:
            for speed_q in SPEEDS_Q:
                directions = (0,) if speed_q == 0 else (-1, 1)
                for direction in directions:
                    for ce_label in CE_LABELS:
                        for seed in seeds:
                            spec = base_config(
                                regime, float(speed_q), direction, ce_label,
                                seed, N=4000)
                            spec['config']['frequency'] = float(frequency)
                            specs.append(spec)
    return specs


def _save_manifest(path, specs, records, jobs):
    identifiers = [run_id(spec) for spec in specs]
    ordered = [records.get(identifier, {
        'run_id': identifier, 'status': 'pending'}) for identifier in identifiers]
    counts = {status: sum(r['status'] == status for r in ordered)
              for status in ('complete', 'failed', 'pending')}
    _atomic_json(path, {
        'experiment': 'moving_speed_frequency_heatmap',
        'expected': len(specs), 'jobs': jobs, 'counts': counts,
        'frequencies_hz': FREQUENCIES.tolist(),
        'speeds_q': SPEEDS_Q.tolist(), 'records': ordered,
    })


def run_sweep(output, jobs):
    specs = heatmap_design()
    identifiers = [run_id(spec) for spec in specs]
    if len(identifiers) != len(set(identifiers)):
        raise RuntimeError('duplicate run IDs')
    runs = output / 'runs'
    runs.mkdir(parents=True, exist_ok=True)
    manifest = output / 'manifest.json'
    records = {}
    pending = []
    for spec, identifier in zip(specs, identifiers):
        path = runs / f'{identifier}.npz'
        if path.exists() and _valid_result(path, identifier):
            records[identifier] = {
                'run_id': identifier, 'status': 'complete',
                'path': str(path), 'reused': True,
            }
        else:
            pending.append(spec)
    _save_manifest(manifest, specs, records, jobs)
    print(f'Heatmap sweep: {len(specs)} expected, '
          f'{len(specs) - len(pending)} complete, {len(pending)} pending')
    if not pending:
        return
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=jobs) as executor:
        futures = {executor.submit(_worker, spec, str(runs)): run_id(spec)
                   for spec in pending}
        for count, future in enumerate(as_completed(futures), 1):
            record = future.result()
            records[record['run_id']] = record
            if count % 25 == 0 or count == len(pending):
                _save_manifest(manifest, specs, records, jobs)
                print(f'{count}/{len(pending)} finished; '
                      f'last={record["status"]}; '
                      f'elapsed={time.monotonic() - started:.1f}s', flush=True)
    _save_manifest(manifest, specs, records, jobs)


def _run_iou(path):
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data['metadata_json']))
        cycle = data['cycle_metrics']
    return metadata, float(np.nanmean(cycle[:, 0]))


def aggregate(output):
    paired = {}
    for path in sorted((output / 'runs').glob('*.npz')):
        metadata, mean_iou = _run_iou(path)
        key = (metadata['regime'], float(metadata['frequency']),
               float(metadata['speed_q']), int(metadata['direction']),
               int(metadata['population_seed']))
        conditions = paired.setdefault(key, {})
        conditions[metadata['ce_label']] = mean_iou
        conditions['_actual_q'] = float(metadata['actual_q'])

    values = {(regime, ce): np.full(
        (len(SPEEDS_Q), len(FREQUENCIES)), np.nan)
        for regime in REGIMES for ce in ('ce7', 'ce13')}
    rows = []
    for regime in REGIMES:
        for i, speed_q in enumerate(SPEEDS_Q):
            for j, frequency in enumerate(FREQUENCIES):
                relevant = [conditions for key, conditions in paired.items()
                            if key[0] == regime
                            and math.isclose(key[1], frequency)
                            and math.isclose(key[2], speed_q)]
                for ce_label in ('ce7', 'ce13'):
                    deltas = [conditions[ce_label] - conditions['off']
                              for conditions in relevant
                              if 'off' in conditions and ce_label in conditions]
                    expected = 5 if speed_q == 0 else 10
                    if len(deltas) != expected:
                        raise RuntimeError(
                            f'incomplete cell {regime=} {frequency=} '
                            f'{speed_q=} {ce_label=}: {len(deltas)}/{expected}')
                    mean = float(np.mean(deltas))
                    sd = float(np.std(deltas, ddof=1))
                    actual_q = float(np.mean(
                        [conditions['_actual_q'] for conditions in relevant]))
                    values[(regime, ce_label)][i, j] = mean
                    rows.append({
                        'regime': regime, 'ce_label': ce_label,
                        'speed_q': speed_q, 'frequency_hz': frequency,
                        'mean_actual_q': actual_q,
                        'n_paired_runs': len(deltas),
                        'mean_delta_iou': mean, 'sd_delta_iou': sd,
                    })
    csv_path = output / 'relative_iou_heatmap.csv'
    with csv_path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(
        output / 'relative_iou_heatmap.npz', frequencies_hz=FREQUENCIES,
        speeds_q=SPEEDS_Q,
        ideal_ce7=values[('ideal', 'ce7')],
        ideal_ce13=values[('ideal', 'ce13')],
        noisy_ce7=values[('noisy', 'ce7')],
        noisy_ce13=values[('noisy', 'ce13')])
    return values


def _rgb(value, limit):
    # Blue = worse than CE off, white = no change, red = better.
    x = max(-1.0, min(1.0, value / limit))
    if x < 0:
        t = 1.0 + x
        return (round(45 + 210 * t), round(92 + 163 * t), 255)
    return (255, round(255 - 183 * x), round(255 - 183 * x))


def write_svg(output, values):
    width, height = 1840, 1160
    panel_w, panel_h = 720, 390
    cell_w, cell_h = 70, 36
    origins = ((150, 100), (1050, 100), (150, 590), (1050, 590))
    panels = ((('ideal', 'ce7'), 'Ideal input — CE radius 7'),
              (('ideal', 'ce13'), 'Ideal input — CE radius 13'),
              (('noisy', 'ce7'), 'Noisy input — CE radius 7'),
              (('noisy', 'ce13'), 'Noisy input — CE radius 13'))
    limit = max(abs(float(np.nanmin(x))) for x in values.values())
    limit = max(limit, max(abs(float(np.nanmax(x))) for x in values.values()))
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,sans-serif;fill:#222}'
        '.title{font-size:28px;font-weight:bold}.panel{font-size:22px;font-weight:bold}'
        '.axis{font-size:16px}.cell{font-size:11px}</style>',
        '<text x="920" y="42" text-anchor="middle" class="title">'
        'Relative spatial IOU: CE − CE off</text>',
        '<text x="920" y="70" text-anchor="middle" class="axis">'
        'N=4,000; width=260; five seeds; both directions for moving stimuli</text>',
    ]
    for (key, title), (ox, oy) in zip(panels, origins):
        matrix = values[key]
        parts.append(f'<text x="{ox + 315}" y="{oy - 18}" '
                     f'text-anchor="middle" class="panel">{html.escape(title)}</text>')
        for i, speed in enumerate(SPEEDS_Q):
            y = oy + (len(SPEEDS_Q) - 1 - i) * cell_h
            parts.append(f'<text x="{ox - 12}" y="{y + 23}" '
                         f'text-anchor="end" class="axis">{speed:g}</text>')
            for j, frequency in enumerate(FREQUENCIES):
                x = ox + j * cell_w
                value = matrix[i, j]
                r, g, b = _rgb(value, limit)
                text_color = '#fff' if abs(value / limit) > 0.55 else '#222'
                parts.append(f'<rect x="{x}" y="{y}" width="{cell_w}" '
                             f'height="{cell_h}" fill="rgb({r},{g},{b})" '
                             f'stroke="white" stroke-width="1"/>')
                parts.append(f'<text x="{x + cell_w/2}" y="{y + 23}" '
                             f'text-anchor="middle" class="cell" '
                             f'style="fill:{text_color}">{value:+.3f}</text>')
        for j, frequency in enumerate(FREQUENCIES):
            x = ox + j * cell_w + cell_w / 2
            parts.append(f'<text x="{x}" y="{oy + len(SPEEDS_Q)*cell_h + 22}" '
                         f'text-anchor="middle" class="axis">{frequency:g}</text>')
        parts.append(f'<text x="{ox + 315}" '
                     f'y="{oy + len(SPEEDS_Q)*cell_h + 51}" '
                     f'text-anchor="middle" class="axis">Frequency (Hz)</text>')
        parts.append(f'<text x="{ox - 80}" y="{oy + 162}" '
                     f'text-anchor="middle" class="axis" '
                     f'transform="rotate(-90 {ox - 80} {oy + 162})">'
                     f'Speed q (widths per τCE)</text>')

    bar_x, bar_y, bar_w, bar_h = 520, 1085, 800, 22
    steps = 200
    for k in range(steps):
        value = -limit + 2 * limit * k / (steps - 1)
        r, g, b = _rgb(value, limit)
        parts.append(f'<rect x="{bar_x + k*bar_w/steps:.2f}" y="{bar_y}" '
                     f'width="{bar_w/steps + .2:.2f}" height="{bar_h}" '
                     f'fill="rgb({r},{g},{b})"/>')
    parts.extend([
        f'<text x="{bar_x}" y="{bar_y + 43}" text-anchor="middle" '
        f'class="axis">−{limit:.3f}</text>',
        f'<text x="{bar_x + bar_w/2}" y="{bar_y + 43}" '
        f'text-anchor="middle" class="axis">0</text>',
        f'<text x="{bar_x + bar_w}" y="{bar_y + 43}" '
        f'text-anchor="middle" class="axis">+{limit:.3f}</text>',
        '</svg>',
    ])
    path = output / 'relative_iou_heatmaps.svg'
    path.write_text('\n'.join(parts))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=Path('results/moving_heatmaps'))
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--summarize-only', action='store_true')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.summarize_only:
        run_sweep(args.output, args.jobs)
    values = aggregate(args.output)
    path = write_svg(args.output, values)
    print(f'Wrote {path}')


if __name__ == '__main__':
    main()
