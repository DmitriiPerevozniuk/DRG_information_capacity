"""Compact Experiment 4 extension: DoD by centered stimulus width.

The design uses paired CE-on and true-CE-off simulations at two frequencies.
Each atomic checkpoint contains one width/frequency/seed baseline and all six
degree-of-distortion conditions, allowing safe restart after interruption.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import os
from pathlib import Path
import subprocess
import time

from numba import njit
import numpy as np

from model import LIF_with_CE


N = 400
T_MS = 2000.0
DT_MS = 0.05
TAU_CE_MS = 220.0
G_CE = 0.22
CE_RADIUS = 3.5
CE_SUPPORT = 7
FREQUENCIES_HZ = np.array([20.0, 80.0])
WIDTHS = np.array([20, 40, 80, 120, 200, 260], dtype=np.int64)
DODS = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
SEEDS = np.arange(5, dtype=np.int64)
CENTER = N // 2
POWER_THRESHOLD = 75.0


@njit(cache=True)
def event_iou(spikes, intended_input, power_threshold=POWER_THRESHOLD):
    """Historical event-level temporal and period-level spatial IOU."""
    n_time, n_neurons = spikes.shape
    time_true = np.zeros(n_time, dtype=np.int8)
    for t in range(n_time):
        if np.sum(intended_input[t]) >= power_threshold:
            time_true[t] = 1

    tp_t = fp_t = fn_t = 0
    tp_s = fp_s = fn_s = 0
    in_stimulus = time_true[0] == 1
    start = 0
    for t in range(1, n_time + 1):
        at_end = t == n_time
        active = False if at_end else time_true[t] == 1
        if at_end or active != in_stimulus:
            end = t
            has_spike = False
            for i in range(start, end):
                if np.sum(spikes[i]) > 0:
                    has_spike = True
                    break
            if in_stimulus:
                if has_spike:
                    tp_t += 1
                else:
                    fn_t += 1
                for neuron in range(n_neurons):
                    neuron_spiked = False
                    intended_sum = 0.0
                    for i in range(start, end):
                        if spikes[i, neuron]:
                            neuron_spiked = True
                        intended_sum += intended_input[i, neuron]
                    neuron_true = intended_sum >= power_threshold
                    if neuron_spiked and neuron_true:
                        tp_s += 1
                    elif neuron_spiked and not neuron_true:
                        fp_s += 1
                    elif not neuron_spiked and neuron_true:
                        fn_s += 1
            elif has_spike:
                fp_t += 1
            in_stimulus = active
            start = t

    temporal_denominator = tp_t + fp_t + fn_t
    spatial_denominator = tp_s + fp_s + fn_s
    temporal = tp_t / temporal_denominator if temporal_denominator else 0.0
    spatial = tp_s / spatial_denominator if spatial_denominator else 0.0
    return temporal, spatial


def git_revision():
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], text=True,
            stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.SubprocessError):
        return 'unknown'


def target_interval(width):
    start = CENTER - int(width) // 2
    return start, start + int(width)


def run_condition(width, frequency, seed, g_ce, dod):
    interval = target_interval(width)
    result = LIF_with_CE(
        N=N, T=T_MS, dt=DT_MS, neighbor_radius=CE_RADIUS,
        CE_spread='equal', tau_ce=TAU_CE_MS, g_ce=g_ce,
        neuron_interval=interval, time_stim=(10.0, T_MS),
        power=75.0, freq=float(frequency), prob=1.0,
        background_noise=True, background_prob=0.05,
        background_power=10.0, mode='weak_periodic',
        return_mask=True, pulse_width_ms=2.5, adjust_power=True,
        DoD=float(dod), seed=int(seed))
    _, voltage, agent, spikes, current, noise = result
    temporal, spatial = event_iou(spikes, current - noise)
    # Ensure large histories become reclaimable before the next paired run.
    del voltage, agent, spikes, current, noise, result
    return temporal, spatial


def cell_path(cells_dir, width, frequency, seed):
    return cells_dir / f'w{int(width):03d}_f{int(frequency):03d}_s{int(seed):02d}.npz'


def valid_cell(path):
    try:
        with np.load(path, allow_pickle=False) as data:
            if not np.array_equal(data['dods'], DODS):
                return False
            for key in ('ce_temporal', 'ce_spatial', 'delta_temporal',
                        'delta_spatial'):
                if data[key].shape != DODS.shape or not np.isfinite(data[key]).all():
                    return False
            return bool(np.isfinite(data['off_temporal']).all()
                        and np.isfinite(data['off_spatial']).all())
    except (OSError, ValueError, KeyError):
        return False


def simulate_cell(spec):
    width, frequency, seed, output_name = spec
    started = time.monotonic()
    # True CE-off is independent of DoD and is calculated once per paired cell.
    off_temporal, off_spatial = run_condition(width, frequency, seed, 0.0, 0.0)
    ce_temporal = np.empty(len(DODS))
    ce_spatial = np.empty(len(DODS))
    for i, dod in enumerate(DODS):
        ce_temporal[i], ce_spatial[i] = run_condition(
            width, frequency, seed, G_CE, dod)
    elapsed = time.monotonic() - started
    destination = Path(output_name)
    temporary = destination.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(
            stream, width=int(width), frequency_hz=float(frequency), seed=int(seed),
            target_interval=np.array(target_interval(width)), dods=DODS,
            off_temporal=off_temporal, off_spatial=off_spatial,
            ce_temporal=ce_temporal, ce_spatial=ce_spatial,
            delta_temporal=ce_temporal - off_temporal,
            delta_spatial=ce_spatial - off_spatial,
            elapsed_seconds=elapsed)
    os.replace(temporary, destination)
    return str(destination), elapsed


def design_specs(cells_dir):
    return [
        (int(width), float(frequency), int(seed),
         str(cell_path(cells_dir, width, frequency, seed)))
        for frequency in FREQUENCIES_HZ
        for width in WIDTHS
        for seed in SEEDS
    ]


def collect(cells_dir):
    shape = (len(FREQUENCIES_HZ), len(WIDTHS), len(DODS), len(SEEDS))
    delta_temporal = np.full(shape, np.nan)
    delta_spatial = np.full(shape, np.nan)
    ce_temporal = np.full(shape, np.nan)
    ce_spatial = np.full(shape, np.nan)
    off_temporal = np.full((len(FREQUENCIES_HZ), len(WIDTHS), len(SEEDS)), np.nan)
    off_spatial = np.full_like(off_temporal, np.nan)
    elapsed = []
    for fi, frequency in enumerate(FREQUENCIES_HZ):
        for wi, width in enumerate(WIDTHS):
            for si, seed in enumerate(SEEDS):
                path = cell_path(cells_dir, width, frequency, seed)
                if not valid_cell(path):
                    continue
                with np.load(path, allow_pickle=False) as data:
                    delta_temporal[fi, wi, :, si] = data['delta_temporal']
                    delta_spatial[fi, wi, :, si] = data['delta_spatial']
                    ce_temporal[fi, wi, :, si] = data['ce_temporal']
                    ce_spatial[fi, wi, :, si] = data['ce_spatial']
                    off_temporal[fi, wi, si] = data['off_temporal']
                    off_spatial[fi, wi, si] = data['off_spatial']
                    elapsed.append(float(data['elapsed_seconds']))
    return dict(
        delta_temporal=delta_temporal, delta_spatial=delta_spatial,
        ce_temporal=ce_temporal, ce_spatial=ce_spatial,
        off_temporal=off_temporal, off_spatial=off_spatial,
        elapsed_seconds=np.array(elapsed))


def write_outputs(output, arrays):
    np.savez_compressed(
        output / 'dod_width_results.npz', frequencies_hz=FREQUENCIES_HZ,
        widths=WIDTHS, dods=DODS, seeds=SEEDS, ce_support=CE_SUPPORT,
        **arrays)
    with (output / 'dod_width_results.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow([
            'frequency_hz', 'stimulus_width', 'width_to_ce_support', 'dod', 'seed',
            'off_temporal_iou', 'ce_temporal_iou', 'delta_temporal_iou',
            'off_spatial_iou', 'ce_spatial_iou', 'delta_spatial_iou'])
        for fi, frequency in enumerate(FREQUENCIES_HZ):
            for wi, width in enumerate(WIDTHS):
                for di, dod in enumerate(DODS):
                    for si, seed in enumerate(SEEDS):
                        writer.writerow([
                            frequency, width, width / CE_SUPPORT, dod, seed,
                            arrays['off_temporal'][fi, wi, si],
                            arrays['ce_temporal'][fi, wi, di, si],
                            arrays['delta_temporal'][fi, wi, di, si],
                            arrays['off_spatial'][fi, wi, si],
                            arrays['ce_spatial'][fi, wi, di, si],
                            arrays['delta_spatial'][fi, wi, di, si]])


def plot_outputs(output, arrays):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    mean = arrays['delta_spatial'].mean(axis=3)
    limit = float(np.max(np.abs(mean)))
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), constrained_layout=True,
                             sharex=True, sharey=True)
    for fi, (axis, frequency) in enumerate(zip(axes, FREQUENCIES_HZ)):
        image = axis.imshow(mean[fi], origin='lower', aspect='auto', cmap='RdBu_r',
                            norm=norm)
        axis.set_xticks(range(len(DODS)), [f'{value:.1f}' for value in DODS])
        axis.set_yticks(range(len(WIDTHS)), [str(value) for value in WIDTHS])
        axis.set_xlabel('Degree of distortion')
        axis.set_title(f'{frequency:g} Hz')
        for wi in range(len(WIDTHS)):
            for di in range(len(DODS)):
                value = mean[fi, wi, di]
                color = 'white' if abs(value) > 0.62 * limit else 'black'
                axis.text(di, wi, f'{value:+.3f}', ha='center', va='center',
                          fontsize=8, color=color)
    axes[0].set_ylabel('Stimulated width (neurons)')
    colorbar = fig.colorbar(image, ax=axes, shrink=0.9)
    colorbar.set_label('Spatial IOU gain (CE − off)')
    fig.suptitle('Interaction of somatotopic distortion and stimulated-field width')
    for extension in ('png', 'svg', 'pdf'):
        kwargs = {'dpi': 300} if extension == 'png' else {}
        fig.savefig(output / f'dod_width_spatial_heatmaps.{extension}',
                    bbox_inches='tight', facecolor='white', **kwargs)
    plt.close(fig)

    selected_widths = (20, 80, 260)
    colors = ('#2166ac', '#7b3294', '#b2182b')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True,
                             sharey=True)
    for fi, (axis, frequency) in enumerate(zip(axes, FREQUENCIES_HZ)):
        for width, color in zip(selected_widths, colors):
            wi = int(np.where(WIDTHS == width)[0][0])
            values = arrays['delta_spatial'][fi, wi]
            line_mean = values.mean(axis=1)
            line_sd = values.std(axis=1, ddof=1)
            axis.plot(DODS, line_mean, marker='o', color=color,
                      label=f'{width} neurons ({width / CE_SUPPORT:.1f}× CE support)')
            axis.fill_between(DODS, line_mean - line_sd, line_mean + line_sd,
                              color=color, alpha=0.16, linewidth=0)
        axis.axhline(0, color='#333333', linewidth=0.9)
        axis.set_xlabel('Degree of distortion')
        axis.set_title(f'{frequency:g} Hz')
        axis.grid(axis='y', color='#dddddd', linewidth=0.7)
        axis.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Spatial IOU gain (CE − off)')
    axes[1].legend(frameon=False, fontsize=9)
    fig.suptitle('Width-dependent loss of the spatial CE benefit')
    for extension in ('png', 'svg', 'pdf'):
        kwargs = {'dpi': 300} if extension == 'png' else {}
        fig.savefig(output / f'dod_width_spatial_trends.{extension}',
                    bbox_inches='tight', facecolor='white', **kwargs)
    plt.close(fig)


def write_manifest(output, complete, total, wall_seconds, arrays=None, jobs=None):
    manifest = {
        'experiment': 'Experiment 4 extension: DoD by stimulated-field width',
        'source_revision': git_revision(),
        'parameters': {
            'N': N, 'T_ms': T_MS, 'dt_ms': DT_MS,
            'tau_ce_ms': TAU_CE_MS, 'g_ce': G_CE,
            'ce_neighbor_radius': CE_RADIUS, 'ce_support_indices': CE_SUPPORT,
            'frequencies_hz': FREQUENCIES_HZ.tolist(),
            'stimulus_widths': WIDTHS.tolist(), 'dods': DODS.tolist(),
            'seeds': SEEDS.tolist(), 'center_index': CENTER,
            'recruitment_probability': 1.0,
            'background_probability': 0.05, 'background_power': 10.0,
            'pulse_width_ms': 2.5, 'adjust_power': True,
            'baseline': 'true CE off (g_ce=0)'},
        'counts': {'complete_cells': int(complete), 'total_cells': int(total),
                   'simulations_per_cell': 1 + len(DODS),
                   'complete_simulations': int(complete) * (1 + len(DODS)),
                   'total_simulations': int(total) * (1 + len(DODS))},
        'jobs': jobs, 'wall_seconds_this_invocation': wall_seconds}
    if arrays is not None and len(arrays['elapsed_seconds']):
        manifest['summed_cell_seconds'] = float(arrays['elapsed_seconds'].sum())
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results/dod_width'))
    parser.add_argument('--jobs', type=int, default=min(64, os.cpu_count() or 1))
    parser.add_argument('--max-cells', type=int)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--finalize-only', action='store_true')
    parser.add_argument('--no-plots', action='store_true')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    total = len(FREQUENCIES_HZ) * len(WIDTHS) * len(SEEDS)
    total_simulations = total * (1 + len(DODS))
    print(f'Design: {total} paired cells, {total_simulations} simulations')
    print(f'Widths={WIDTHS.tolist()}, DoD={DODS.tolist()}, '
          f'frequencies={FREQUENCIES_HZ.tolist()}, seeds={SEEDS.tolist()}')
    if args.dry_run:
        return

    args.output.mkdir(parents=True, exist_ok=True)
    cells_dir = args.output / 'cells'
    cells_dir.mkdir(exist_ok=True)
    specs = design_specs(cells_dir)
    pending = [spec for spec in specs if not valid_cell(Path(spec[3]))]
    if args.max_cells is not None:
        pending = pending[:args.max_cells]
    print(f'{total - sum(not valid_cell(Path(s[3])) for s in specs)}/{total} '
          f'cells already complete; launching {len(pending)}')
    started = time.monotonic()
    failures = []
    if pending and not args.finalize_only:
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(pending))) as executor:
            futures = {executor.submit(simulate_cell, spec): spec for spec in pending}
            for count, future in enumerate(as_completed(futures), 1):
                try:
                    path, elapsed = future.result()
                    if count == 1 or count % 5 == 0 or count == len(pending):
                        print(f'{count}/{len(pending)} finished; '
                              f'last={Path(path).name}; cell={elapsed:.1f}s', flush=True)
                except Exception as error:  # Preserve other checkpoints on failure.
                    failures.append((futures[future], repr(error)))
                    print(f'FAILED {futures[future]}: {error!r}', flush=True)
    wall = time.monotonic() - started
    complete = sum(valid_cell(Path(spec[3])) for spec in specs)
    arrays = collect(cells_dir)
    # Finalization may happen on a different machine without rerunning any
    # simulations. Preserve the production-run provenance in that case.
    manifest_path = args.output / 'manifest.json'
    if not args.finalize_only or not manifest_path.exists():
        write_manifest(args.output, complete, total, wall, arrays, args.jobs)
    if failures:
        (args.output / 'failures.json').write_text(json.dumps(failures, indent=2))
        raise SystemExit(f'{len(failures)} cells failed')
    if complete != total:
        print(f'Run remains incomplete: {complete}/{total} valid cells')
        return
    if not all(np.isfinite(value).all() for key, value in arrays.items()
               if key != 'elapsed_seconds'):
        raise RuntimeError('complete checkpoint set contains non-finite values')
    write_outputs(args.output, arrays)
    if not args.no_plots:
        plot_outputs(args.output, arrays)
    print(f'Complete: {total}/{total} cells, {total_simulations} simulations; '
          f'invocation wall time={wall:.1f}s')


if __name__ == '__main__':
    main()
