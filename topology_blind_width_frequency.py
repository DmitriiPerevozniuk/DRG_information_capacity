"""Reviewer control: randomized versus topology-blind CE by width/frequency.

Topology-blind CE is a yoked replay of the population-average chemical drive
from the paired fully randomized (DoD=1) CE simulation. Thus every neuron gets
the same 220-ms-decayed signal and its mean drive matches randomized CE at every
time step, while all spatial information in the CE projection is removed.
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

from dod_width_experiment import event_iou
from model import LIF_with_CE, create_stimulation


N = 400
T_MS = 2000.0
DT_MS = 0.05
TAU_M_MS = 20.0
TAU_CE_MS = 220.0
G_CE = 0.22
T_REF_MS = 2.0
CE_RADIUS = 3.5
CE_SUPPORT = 7
WIDTHS = np.array([20, 40, 80, 120, 200, 260], dtype=np.int64)
FREQUENCIES_HZ = np.linspace(2.0, 200.0, 81)
SEEDS = np.arange(5, dtype=np.int64)
CENTER = N // 2


@njit(cache=True)
def run_common_drive_kernel(num_steps, N, dt, tau_m, v_rest, v_thresh,
                            v_reset, I_ext, ce_drive, v, spike_train, t_ref):
    """LIF update with one identical, externally replayed CE drive per step."""
    inv_tau_m_dt = dt / tau_m
    ref_steps = int(t_ref / dt)
    ref_counts = np.zeros(N, dtype=np.int32)
    spikes = np.zeros(N, dtype=np.float32)
    for i in range(num_steps):
        for j in range(N):
            if ref_counts[j] > 0:
                ref_counts[j] -= 1
                v[j] = v_reset[j]
                spikes[j] = 0.0
            else:
                total = I_ext[i, j] + ce_drive[i]
                v[j] += (-(v[j] - v_rest[j]) + total) * inv_tau_m_dt
                if v[j] >= v_thresh[j]:
                    v[j] = v_reset[j]
                    spikes[j] = 1.0
                    ref_counts[j] = ref_steps
                else:
                    spikes[j] = 0.0
            spike_train[i, j] = spikes[j] > 0.0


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


def initial_population(seed):
    """Reproduce the exact population initialization in LIF_with_CE."""
    rng = np.random.RandomState(int(seed))
    voltage = (-65.0 + 2.0 * (rng.random(N).astype(np.float32) - 0.5) * 10.0)
    rest = voltage.copy()
    threshold = voltage + (0.5 + rng.random(N).astype(np.float32)) * 25.0
    reset = voltage - 10.0
    return voltage, rest, threshold, reset


def run_standard(width, frequency, seed, g_ce, dod):
    result = LIF_with_CE(
        N=N, T=T_MS, dt=DT_MS, neighbor_radius=CE_RADIUS,
        CE_spread='equal', tau_ce=TAU_CE_MS, g_ce=g_ce,
        neuron_interval=target_interval(width), time_stim=(10.0, T_MS),
        tau_m=TAU_M_MS, v_rest=-65.0, t_ref=T_REF_MS,
        power=75.0, freq=float(frequency), prob=1.0,
        vary_thresh=True, v_spread=10.0, background_noise=True,
        background_prob=0.05, background_power=10.0,
        mode='weak_periodic', return_mask=True, pulse_width_ms=2.5,
        adjust_power=True, DoD=float(dod), seed=int(seed))
    return result


def run_topology_blind(current, common_ce_drive, seed):
    voltage, rest, threshold, reset = initial_population(seed)
    spikes = np.zeros(current.shape, dtype=np.bool_)
    run_common_drive_kernel(
        current.shape[0], N, DT_MS, TAU_M_MS, rest, threshold, reset,
        current, common_ce_drive, voltage, spikes, T_REF_MS)
    return spikes


def cell_path(cells_dir, frequency_index, width, seed):
    return cells_dir / f'f{frequency_index:03d}_w{int(width):03d}_s{int(seed):02d}.npz'


def valid_cell(path):
    required = ('off_spatial', 'random_spatial', 'blind_spatial',
                'random_minus_off', 'random_minus_blind',
                'mean_random_ce_drive', 'mean_blind_ce_drive',
                'max_drive_match_error')
    try:
        with np.load(path, allow_pickle=False) as data:
            return all(key in data and data[key].shape == ()
                       and np.isfinite(data[key]).all() for key in required)
    except (OSError, ValueError, KeyError):
        return False


def simulate_cell(spec):
    frequency_index, width, seed, destination_name = spec
    frequency = float(FREQUENCIES_HZ[frequency_index])
    started = time.monotonic()

    off = run_standard(width, frequency, seed, g_ce=0.0, dod=0.0)
    _, off_voltage, off_agent, off_spikes, off_current, off_noise = off
    off_temporal, off_spatial = event_iou(off_spikes, off_current - off_noise)
    del off_voltage, off_agent, off_spikes, off_current, off_noise, off

    randomized = run_standard(width, frequency, seed, g_ce=G_CE, dod=1.0)
    _, random_voltage, random_agent, random_spikes, current, noise = randomized
    random_temporal, random_spatial = event_iou(random_spikes, current - noise)

    # c_history is recorded after deposition and before decay. The randomized
    # membrane update uses decay*c_history, so its population-average CE drive is
    # exactly g_ce*decay*mean(c_history). Replaying this scalar removes topology.
    decay = 1.0 - DT_MS / TAU_CE_MS
    common_ce_drive = (G_CE * decay * random_agent.mean(axis=1)).astype(np.float32)
    blind_spikes = run_topology_blind(current, common_ce_drive, seed)
    blind_temporal, blind_spatial = event_iou(blind_spikes, current - noise)

    # The scalar is broadcast to all neurons, so these two values are identical
    # by construction; retain both and the maximum time-resolved error as audit.
    random_mean_drive = G_CE * decay * random_agent.mean(axis=1)
    mean_random_drive = float(random_mean_drive.mean())
    mean_blind_drive = float(common_ce_drive.mean())
    max_match_error = float(np.max(np.abs(random_mean_drive - common_ce_drive)))
    elapsed = time.monotonic() - started

    destination = Path(destination_name)
    temporary = destination.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(
            stream, frequency_index=int(frequency_index),
            frequency_hz=frequency, width=int(width), seed=int(seed),
            width_to_ce_support=float(width / CE_SUPPORT),
            off_temporal=off_temporal, off_spatial=off_spatial,
            random_temporal=random_temporal, random_spatial=random_spatial,
            blind_temporal=blind_temporal, blind_spatial=blind_spatial,
            random_minus_off=random_spatial - off_spatial,
            random_minus_blind=random_spatial - blind_spatial,
            mean_random_ce_drive=mean_random_drive,
            mean_blind_ce_drive=mean_blind_drive,
            max_drive_match_error=max_match_error,
            elapsed_seconds=elapsed)
    os.replace(temporary, destination)
    del random_voltage, random_agent, random_spikes, blind_spikes
    del current, noise, randomized, common_ce_drive, random_mean_drive
    return str(destination), elapsed


def design_specs(cells_dir):
    return [
        (fi, int(width), int(seed), str(cell_path(cells_dir, fi, width, seed)))
        for fi in range(len(FREQUENCIES_HZ))
        for width in WIDTHS
        for seed in SEEDS
    ]


def collect(cells_dir):
    shape = (len(FREQUENCIES_HZ), len(WIDTHS), len(SEEDS))
    keys = ('off_temporal', 'off_spatial', 'random_temporal', 'random_spatial',
            'blind_temporal', 'blind_spatial', 'random_minus_off',
            'random_minus_blind', 'mean_random_ce_drive',
            'mean_blind_ce_drive', 'max_drive_match_error')
    arrays = {key: np.full(shape, np.nan) for key in keys}
    elapsed = []
    for fi in range(len(FREQUENCIES_HZ)):
        for wi, width in enumerate(WIDTHS):
            for si, seed in enumerate(SEEDS):
                path = cell_path(cells_dir, fi, width, seed)
                if not valid_cell(path):
                    continue
                with np.load(path, allow_pickle=False) as data:
                    for key in keys:
                        arrays[key][fi, wi, si] = data[key]
                    elapsed.append(float(data['elapsed_seconds']))
    arrays['elapsed_seconds'] = np.asarray(elapsed)
    return arrays


def write_outputs(output, arrays):
    np.savez_compressed(
        output / 'topology_blind_results.npz',
        frequencies_hz=FREQUENCIES_HZ, widths=WIDTHS,
        width_to_ce_support=WIDTHS / CE_SUPPORT, seeds=SEEDS,
        ce_support=CE_SUPPORT, **arrays)
    with (output / 'topology_blind_results.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow([
            'frequency_hz', 'stimulus_width', 'width_to_ce_support', 'seed',
            'off_spatial_iou', 'random_spatial_iou', 'blind_spatial_iou',
            'random_minus_off', 'random_minus_blind',
            'off_temporal_iou', 'random_temporal_iou', 'blind_temporal_iou',
            'mean_random_ce_drive', 'mean_blind_ce_drive',
            'max_drive_match_error'])
        for fi, frequency in enumerate(FREQUENCIES_HZ):
            for wi, width in enumerate(WIDTHS):
                for si, seed in enumerate(SEEDS):
                    writer.writerow([
                        frequency, width, width / CE_SUPPORT, seed,
                        arrays['off_spatial'][fi, wi, si],
                        arrays['random_spatial'][fi, wi, si],
                        arrays['blind_spatial'][fi, wi, si],
                        arrays['random_minus_off'][fi, wi, si],
                        arrays['random_minus_blind'][fi, wi, si],
                        arrays['off_temporal'][fi, wi, si],
                        arrays['random_temporal'][fi, wi, si],
                        arrays['blind_temporal'][fi, wi, si],
                        arrays['mean_random_ce_drive'][fi, wi, si],
                        arrays['mean_blind_ce_drive'][fi, wi, si],
                        arrays['max_drive_match_error'][fi, wi, si]])

    with (output / 'topology_blind_summary.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow([
            'frequency_hz', 'stimulus_width', 'width_to_ce_support', 'n_seeds',
            'random_minus_off_mean', 'random_minus_off_sd',
            'random_minus_blind_mean', 'random_minus_blind_sd'])
        for fi, frequency in enumerate(FREQUENCIES_HZ):
            for wi, width in enumerate(WIDTHS):
                first = arrays['random_minus_off'][fi, wi]
                second = arrays['random_minus_blind'][fi, wi]
                writer.writerow([
                    frequency, width, width / CE_SUPPORT, len(SEEDS),
                    first.mean(), first.std(ddof=1),
                    second.mean(), second.std(ddof=1)])


def plot_outputs(output, arrays):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    first = arrays['random_minus_off'].mean(axis=2)
    second = arrays['random_minus_blind'].mean(axis=2)
    limit = float(max(np.max(np.abs(first)), np.max(np.abs(second))))
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
    width_ratios = WIDTHS / CE_SUPPORT
    x_edges = np.r_[
        width_ratios[0] - (width_ratios[1] - width_ratios[0]) / 2,
        (width_ratios[:-1] + width_ratios[1:]) / 2,
        width_ratios[-1] + (width_ratios[-1] - width_ratios[-2]) / 2]
    frequency_edges = np.r_[
        FREQUENCIES_HZ[0] - (FREQUENCIES_HZ[1] - FREQUENCIES_HZ[0]) / 2,
        (FREQUENCIES_HZ[:-1] + FREQUENCIES_HZ[1:]) / 2,
        FREQUENCIES_HZ[-1] + (FREQUENCIES_HZ[-1] - FREQUENCIES_HZ[-2]) / 2]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6), constrained_layout=True,
                             sharex=True, sharey=True)
    titles = ('Randomized CE − no CE', 'Randomized CE − topology-blind CE')
    for axis, values, title in zip(axes, (first, second), titles):
        image = axis.pcolormesh(x_edges, frequency_edges, values,
                                cmap='RdBu_r', norm=norm, shading='flat')
        axis.set_title(title)
        axis.set_xlabel('Stimulus width / CE range')
        axis.set_xticks(width_ratios)
        axis.set_xticklabels([f'{value:.1f}' for value in width_ratios], rotation=30)
        axis.set_ylim(2, 200)
        axis.set_yticks(np.arange(20, 201, 20))
    axes[0].set_ylabel('Stimulation frequency (Hz)')
    colorbar = fig.colorbar(image, ax=axes, shrink=0.9, pad=0.025)
    colorbar.set_label('Spatial IOU difference')
    fig.suptitle('Does randomized CE provide topology-specific spatial gain?')
    for extension in ('png', 'svg', 'pdf'):
        kwargs = {'dpi': 300} if extension == 'png' else {}
        fig.savefig(output / f'topology_blind_spatial_heatmaps.{extension}',
                    bbox_inches='tight', facecolor='white', **kwargs)
    plt.close(fig)


def write_manifest(output, complete, total, wall, arrays, jobs):
    manifest = {
        'experiment': 'Reviewer topology-blind CE control',
        'source_revision': git_revision(),
        'topology_blind_definition': (
            'Per-seed yoked replay of the randomized-CE population-average '
            'chemical drive at every time step.'),
        'parameters': {
            'N': N, 'T_ms': T_MS, 'dt_ms': DT_MS,
            'tau_ce_ms': TAU_CE_MS, 'g_ce': G_CE,
            'ce_neighbor_radius': CE_RADIUS, 'ce_support_indices': CE_SUPPORT,
            'randomized_dod': 1.0,
            'frequencies_hz': FREQUENCIES_HZ.tolist(),
            'stimulus_widths': WIDTHS.tolist(),
            'width_to_ce_support': (WIDTHS / CE_SUPPORT).tolist(),
            'seeds': SEEDS.tolist()},
        'counts': {
            'complete_cells': int(complete), 'total_cells': int(total),
            'simulations_per_cell': 3,
            'complete_simulations': int(complete) * 3,
            'total_simulations': int(total) * 3},
        'jobs': int(jobs), 'wall_seconds_this_invocation': float(wall),
        'summed_cell_seconds': float(arrays['elapsed_seconds'].sum()),
        'maximum_drive_match_error': float(
            np.nanmax(arrays['max_drive_match_error']))}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=Path('results/topology_blind_width_frequency'))
    parser.add_argument('--jobs', type=int, default=min(64, os.cpu_count() or 1))
    parser.add_argument('--max-cells', type=int)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--finalize-only', action='store_true')
    parser.add_argument('--no-plots', action='store_true')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    total = len(FREQUENCIES_HZ) * len(WIDTHS) * len(SEEDS)
    print(f'Design: {total} paired cells, {total * 3} simulations')
    print(f'{len(FREQUENCIES_HZ)} frequencies from {FREQUENCIES_HZ[0]:g} to '
          f'{FREQUENCIES_HZ[-1]:g} Hz; widths={WIDTHS.tolist()}; '
          f'seeds={SEEDS.tolist()}')
    if args.dry_run:
        return

    args.output.mkdir(parents=True, exist_ok=True)
    cells_dir = args.output / 'cells'
    cells_dir.mkdir(exist_ok=True)
    specs = design_specs(cells_dir)
    pending_all = [spec for spec in specs if not valid_cell(Path(spec[3]))]
    pending = pending_all[:args.max_cells] if args.max_cells is not None else pending_all
    print(f'{total - len(pending_all)}/{total} cells already complete; '
          f'launching {len(pending)}')
    started = time.monotonic()
    failures = []
    if pending and not args.finalize_only:
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(pending))) as executor:
            futures = {executor.submit(simulate_cell, spec): spec for spec in pending}
            for count, future in enumerate(as_completed(futures), 1):
                try:
                    path, elapsed = future.result()
                    if count == 1 or count % 50 == 0 or count == len(pending):
                        print(f'{count}/{len(pending)} finished; '
                              f'last={Path(path).name}; cell={elapsed:.1f}s', flush=True)
                except Exception as error:
                    failures.append((futures[future], repr(error)))
                    print(f'FAILED {futures[future]}: {error!r}', flush=True)
    wall = time.monotonic() - started
    complete = sum(valid_cell(Path(spec[3])) for spec in specs)
    arrays = collect(cells_dir)
    manifest_path = args.output / 'manifest.json'
    if not args.finalize_only or not manifest_path.exists():
        write_manifest(args.output, complete, total, wall, arrays, args.jobs)
    if failures:
        (args.output / 'failures.json').write_text(json.dumps(failures, indent=2))
        raise SystemExit(f'{len(failures)} cells failed')
    if complete != total:
        print(f'Run remains incomplete: {complete}/{total} valid cells')
        return
    for key, values in arrays.items():
        if not np.isfinite(values).all():
            raise RuntimeError(f'non-finite values in {key}')
    write_outputs(args.output, arrays)
    if not args.no_plots:
        plot_outputs(args.output, arrays)
    print(f'Complete: {total}/{total} cells, {total * 3} simulations; '
          f'invocation wall time={wall:.1f}s')


if __name__ == '__main__':
    main()
