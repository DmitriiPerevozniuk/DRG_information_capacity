"""Compare the legacy IOU ground truth with an intended-stimulus mask.

This is a separate analysis; it does not alter model.py or the source notebooks.
By default it runs a representative subset of the paper's frequency/radius map.
Use ``--full`` to run all 81 x 120 points. Results are saved as a compressed NPZ.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import time
from pathlib import Path

import numpy as np
from numba import njit

from model import connectivity, create_stimulation


FULL_FREQUENCIES = np.linspace(2.0, 200.0, 81)
FULL_RADII = np.arange(0.0, 60.0, 0.5)
# Exact members of the full grids, including low/middle/high frequencies and CE.
QUICK_FREQUENCIES = FULL_FREQUENCIES[[0, 10, 20, 30, 40, 50, 60, 70, 80]]
QUICK_RADII = FULL_RADII[[0, 1, 2, 4, 7, 10, 20, 40, 80, 119]]


def intended_periodic_mask(num_steps, N, dt, neuron_interval, time_interval_ms,
                           freq, pulse_width_ms):
    """Mark every intended target during every scheduled pulse.

    Unlike the realized weak-periodic input, this ignores recruitment failures.
    Pulse phase and integer discretization match create_stimulation in model.py.
    """
    intervals = np.asarray(neuron_interval, dtype=np.int64)
    if intervals.shape == (2,):
        intervals = intervals.reshape(1, 2)
    start = max(0, min(int(time_interval_ms[0] / dt), num_steps))
    end = max(0, min(int(time_interval_ms[1] / dt), num_steps))
    mask = np.zeros((num_steps, N), dtype=np.bool_)
    if end <= start:
        return mask
    period_steps = int((1000.0 / freq) / dt)
    width_steps = int(pulse_width_ms / dt)
    pulse = (np.arange(start, end) % period_steps) < width_steps
    for n_start, n_end in intervals:
        mask[start:end, n_start:n_end] = pulse[:, None]
    return mask


@njit(fastmath=True, cache=True)
def _run_spikes_only(num_steps, N, dt, tau_ce, g_ce, tau_m, rest, threshold,
                     reset, weights, current, voltage, agent, previous_spikes,
                     spike_train, t_ref):
    """The model kernel without unused voltage/agent history allocations."""
    decay_c = 1.0 - dt / tau_ce
    inv_tau_m_dt = dt / tau_m
    refractory_steps = int(t_ref / dt)
    refractory = np.zeros(N, dtype=np.int32)
    for i in range(num_steps):
        for source in range(N):
            if previous_spikes[source] > 0:
                for target in range(N):
                    agent[target] += weights[target, source]
        for neuron in range(N):
            agent[neuron] *= decay_c
            if refractory[neuron] > 0:
                refractory[neuron] -= 1
                voltage[neuron] = reset[neuron]
                previous_spikes[neuron] = 0
            else:
                total_input = current[i, neuron] + g_ce * agent[neuron]
                voltage[neuron] += (-(voltage[neuron] - rest[neuron])
                                    + total_input) * inv_tau_m_dt
                if voltage[neuron] >= threshold[neuron]:
                    voltage[neuron] = reset[neuron]
                    previous_spikes[neuron] = 1
                    refractory[neuron] = refractory_steps
                else:
                    previous_spikes[neuron] = 0
            spike_train[i, neuron] = previous_spikes[neuron]


def simulate_spikes(freq, radius, recruitment_probability, background_probability):
    """Run the exact model dynamics while retaining only arrays needed for IOU."""
    N, T, dt, seed = 400, 2000.0, 0.05, 0
    num_steps = len(np.arange(0, T, dt))
    weights = connectivity(N, radius, 'equal', 0.0, seed)
    rng = np.random.RandomState(seed)
    voltage = (np.ones(N, dtype=np.float32) * -65.0
               + 2 * (rng.random(N).astype(np.float32) - 0.5) * 10.0)
    rest = voltage.copy()
    threshold = voltage + (0.5 + rng.random(N).astype(np.float32)) * 25.0
    reset = voltage - 10.0
    current, background = create_stimulation(
        num_steps, N, dt, mode='weak_periodic', neuron_interval=(70, 330),
        time_interval_ms=(10, 10000), power=750.0 / 2.5,
        prob=recruitment_probability, freq=freq, pulse_width_ms=2.5,
        background_noise=True, background_prob=background_probability,
        background_power=10.0, return_mask=True, seed=seed)
    agent = np.zeros(N, dtype=np.float32)
    previous_spikes = np.zeros(N, dtype=np.float32)
    spikes = np.zeros((num_steps, N), dtype=np.bool_)
    _run_spikes_only(num_steps, N, dt, 220.0, 0.22, 20.0, rest, threshold,
                     reset, weights, current, voltage, agent, previous_spikes,
                     spikes, 2.0)
    return spikes, current, background


@njit(cache=True)
def _iou_from_truth(spikes, truth):
    """Calculate temporal/spatial IOU from an explicit boolean input mask."""
    n_time, n_neurons = spikes.shape
    time_true = np.zeros(n_time, dtype=np.bool_)
    for t in range(n_time):
        for n in range(n_neurons):
            if truth[t, n]:
                time_true[t] = True
                break

    tp_t = fp_t = fn_t = 0
    tp_s = fp_s = fn_s = 0
    in_stim = time_true[0]
    start = 0
    for t in range(1, n_time + 1):
        current = False if t == n_time else time_true[t]
        if t == n_time or current != in_stim:
            has_spike = False
            for i in range(start, t):
                for n in range(n_neurons):
                    if spikes[i, n]:
                        has_spike = True
                        break
                if has_spike:
                    break
            if in_stim:
                if has_spike:
                    tp_t += 1
                else:
                    fn_t += 1
                for n in range(n_neurons):
                    predicted = False
                    actual = False
                    for i in range(start, t):
                        predicted = predicted or spikes[i, n]
                        actual = actual or truth[i, n]
                    if predicted and actual:
                        tp_s += 1
                    elif predicted:
                        fp_s += 1
                    elif actual:
                        fn_s += 1
            elif has_spike:
                fp_t += 1
            in_stim = current
            start = t
    den_t = tp_t + fp_t + fn_t
    den_s = tp_s + fp_s + fn_s
    return ((tp_t / den_t if den_t else 0.0),
            (tp_s / den_s if den_s else 0.0))


@njit(cache=True)
def _legacy_iou(spikes, input_without_background, power):
    """Exact threshold-based IOU logic from CE_optimization.ipynb cell 6."""
    n_time, n_neurons = spikes.shape
    time_true = np.zeros(n_time, dtype=np.bool_)
    for t in range(n_time):
        total = 0.0
        for n in range(n_neurons):
            total += input_without_background[t, n]
        time_true[t] = total >= power

    # Spatial truth depends on the stimulation blocks above, so reproduce the
    # notebook directly rather than trying to encode it as a per-sample mask.
    tp_t = fp_t = fn_t = 0
    tp_s = fp_s = fn_s = 0
    in_stim = time_true[0]
    start = 0
    for t in range(1, n_time + 1):
        current = False if t == n_time else time_true[t]
        if t == n_time or current != in_stim:
            has_spike = False
            for i in range(start, t):
                for n in range(n_neurons):
                    if spikes[i, n]:
                        has_spike = True
                        break
                if has_spike:
                    break
            if in_stim:
                if has_spike:
                    tp_t += 1
                else:
                    fn_t += 1
                for n in range(n_neurons):
                    predicted = False
                    cumulative_input = 0.0
                    for i in range(start, t):
                        predicted = predicted or spikes[i, n]
                        cumulative_input += input_without_background[i, n]
                    actual = cumulative_input >= power
                    if predicted and actual:
                        tp_s += 1
                    elif predicted:
                        fp_s += 1
                    elif actual:
                        fn_s += 1
            elif has_spike:
                fp_t += 1
            in_stim = current
            start = t
    den_t = tp_t + fp_t + fn_t
    den_s = tp_s + fp_s + fn_s
    return ((tp_t / den_t if den_t else 0.0),
            (tp_s / den_s if den_s else 0.0))


def simulate_point(freq, radius, recruitment_probability, background_probability):
    spikes, current, background = simulate_spikes(
        freq, radius, recruitment_probability, background_probability)
    intended = intended_periodic_mask(
        spikes.shape[0], 400, 0.05, (70, 330), (10, 10000), freq, 2.5)
    legacy = _legacy_iou(spikes, current - background, 75.0)
    corrected = _iou_from_truth(spikes, intended)
    return legacy, corrected


def _point_job(arguments):
    i, j, freq, radius, recruitment, background = arguments
    legacy, intended = simulate_point(freq, radius, recruitment, background)
    return i, j, legacy, intended


def run_map(frequencies, radii, recruitment_probability, background_probability,
            output, condition, jobs):
    legacy = np.zeros((len(frequencies), len(radii), 2), dtype=np.float64)
    intended = np.zeros_like(legacy)
    started = time.monotonic()
    total = len(frequencies) * len(radii)
    done = 0
    arguments = ((i, j, freq, radius, recruitment_probability, background_probability)
                 for i, freq in enumerate(frequencies)
                 for j, radius in enumerate(radii))
    if jobs == 1:
        results = map(_point_job, arguments)
    else:
        executor = ProcessPoolExecutor(max_workers=jobs)
        results = executor.map(_point_job, arguments, chunksize=2)
    try:
        for i, j, old_score, new_score in results:
            legacy[i, j], intended[i, j] = old_score, new_score
            done += 1
            if done % len(radii) == 0:
                elapsed = time.monotonic() - started
                print(f'{condition}: {done}/{total} points ({elapsed:.1f} s)', flush=True)
    finally:
        if jobs != 1:
            executor.shutdown()

    # Maps in the paper are often shown relative to radius zero.
    legacy_relative = legacy - legacy[:, :1, :]
    intended_relative = intended - intended[:, :1, :]
    np.savez_compressed(
        output, frequencies=frequencies, radii=radii, legacy=legacy,
        intended=intended, raw_difference=intended - legacy,
        legacy_relative=legacy_relative, intended_relative=intended_relative,
        relative_difference=intended_relative - legacy_relative,
        recruitment_probability=recruitment_probability,
        background_probability=background_probability, condition=condition)
    return legacy, intended, legacy_relative, intended_relative


def report(legacy, intended, legacy_relative, intended_relative):
    raw = intended - legacy
    relative = intended_relative - legacy_relative
    labels = ('temporal', 'spatial')
    print('\nComparison summary')
    for component, label in enumerate(labels):
        changed = np.count_nonzero(raw[:, :, component])
        print(f'  {label}: {changed}/{raw[:, :, component].size} raw cells changed; '
              f'max |change|={np.max(np.abs(raw[:, :, component])):.12g}; '
              f'max relative-map |change|={np.max(np.abs(relative[:, :, component])):.12g}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', action='store_true', help='Run the complete 81 x 120 grid')
    parser.add_argument('--condition', choices=('noisy', 'ideal'), default='noisy')
    parser.add_argument('--jobs', type=int, default=1,
                        help='Worker processes (default 1; each needs about 300 MB)')
    parser.add_argument('--output', type=Path, help='New .npz file (default chosen from options)')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    frequencies = FULL_FREQUENCIES if args.full else QUICK_FREQUENCIES
    radii = FULL_RADII if args.full else QUICK_RADII
    if args.condition == 'noisy':
        recruitment, background = 0.75, 0.25
    else:
        recruitment, background = 1.0, 0.05
    suffix = 'full' if args.full else 'quick'
    output = args.output or Path(f'intended_mask_{args.condition}_{suffix}.npz')
    if output.exists():
        parser.error(f'refusing to overwrite existing file: {output}')
    legacy, intended, legacy_relative, intended_relative = run_map(
        frequencies, radii, recruitment, background, output, args.condition, args.jobs)
    report(legacy, intended, legacy_relative, intended_relative)
    print(f'Saved {output}')


if __name__ == '__main__':
    main()
