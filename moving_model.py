"""Sparse, streaming DRG model for a moving one-dimensional stimulus.

This module is separate from model.py. The reference model remains unchanged.
Only compact per-cycle and fixed-bin summaries are retained by default.
"""

from dataclasses import asdict, dataclass
import math
import platform
import subprocess

import numba
from numba import njit
import numpy as np


CYCLE_COLUMNS = (
    'spatial_iou', 'response_centroid', 'centroid_error', 'trailing_lag',
    'response_width', 'total_spikes', 'target_spikes', 'behind_spikes',
    'ahead_spikes', 'asymmetry', 'intended_width',
)


@dataclass(frozen=True)
class MovingConfig:
    N: int = 4000
    dt: float = 0.05
    stimulus_width: int = 260
    margin: int = 500
    speed_q: float = 1.0
    direction: int = 1
    static_active_ms: float = 2000.0
    pre_ms: float = 220.0
    post_ms: float = 440.0
    frequency: float = 50.0
    pulse_width_ms: float = 2.5
    recruitment_probability: float = 0.75
    background_probability: float = 0.25
    background_power: float = 10.0
    power: float = 75.0
    adjust_power: bool = True
    neighbor_radius: float = 7.0
    CE_spread: str = 'equal'
    tau_ce: float = 220.0
    g_ce: float = 0.22
    tau_m: float = 20.0
    v_rest: float = -65.0
    v_spread: float = 10.0
    vary_thresh: bool = True
    t_ref: float = 2.0
    bin_ms: float = 10.0
    population_seed: int = 0
    stimulus_seed: int = 10000


def _git_revision():
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], text=True,
            stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.SubprocessError):
        return 'unknown'


def local_coupling(neighbor_radius, spread='equal'):
    """Return sorted local offsets and float32 weights without wrap-around."""
    if not np.isfinite(neighbor_radius) or neighbor_radius < 0:
        raise ValueError('neighbor_radius must be finite and nonnegative')
    if spread not in ('equal', 'gaussian'):
        raise ValueError("spread must be 'equal' or 'gaussian'")
    if spread == 'gaussian' and neighbor_radius == 0:
        return np.empty(0, np.int32), np.empty(0, np.float32)
    extent = int(math.floor(neighbor_radius))
    offsets = np.arange(-extent, extent + 1, dtype=np.int32)
    if spread == 'equal':
        weights = np.ones(len(offsets), dtype=np.float32)
    else:
        sigma = neighbor_radius / 3.0
        weights = np.exp(-(offsets.astype(np.float32) ** 2)
                         / (2 * sigma * sigma)).astype(np.float32)
    return offsets, weights


def prepare_moving_config(config):
    """Validate settings and construct an aligned trajectory description."""
    c = config
    if c.N <= 0 or c.stimulus_width <= 0 or c.stimulus_width > c.N:
        raise ValueError('invalid population or stimulus width')
    if c.dt <= 0 or c.tau_ce <= 0 or c.tau_m <= 0:
        raise ValueError('dt, tau_ce and tau_m must be positive')
    if c.frequency <= 0 or c.pulse_width_ms < c.dt:
        raise ValueError('invalid frequency or pulse width')
    if not 0 <= c.recruitment_probability <= 1:
        raise ValueError('recruitment_probability must be in [0, 1]')
    if not 0 <= c.background_probability <= 1:
        raise ValueError('background_probability must be in [0, 1]')
    if c.speed_q < 0:
        raise ValueError('speed_q must be nonnegative')
    if c.speed_q == 0:
        if c.direction != 0:
            raise ValueError('static configurations require direction=0')
    elif c.direction not in (-1, 1):
        raise ValueError('moving configurations require direction=-1 or 1')
    if c.margin < 0 or 2 * c.margin + c.stimulus_width >= c.N:
        raise ValueError('margins leave no movement path')
    for seed in (c.population_seed, c.stimulus_seed):
        if int(seed) != seed or not 0 <= seed <= 2**32 - 1:
            raise ValueError('seeds must be uint32 integers')

    period_steps = int((1000.0 / c.frequency) / c.dt)
    pulse_steps = int(c.pulse_width_ms / c.dt)
    if period_steps < 1 or not 1 <= pulse_steps <= period_steps:
        raise ValueError('pulse must fit within a stimulation period')
    pre_steps = int(round(c.pre_ms / c.dt))
    post_steps = int(round(c.post_ms / c.dt))
    distance = c.N - 2 * c.margin - c.stimulus_width
    if c.speed_q == 0:
        cycles = max(1, int(round(c.static_active_ms / (period_steps * c.dt))))
        velocity = 0.0
        left_start = (c.N - c.stimulus_width) / 2.0
    else:
        target_velocity = c.speed_q * c.stimulus_width / c.tau_ce
        desired_ms = distance / target_velocity
        cycles = max(1, int(round(desired_ms / (period_steps * c.dt))))
        motion_ms = cycles * period_steps * c.dt
        velocity = distance / motion_ms
        left_start = (c.margin if c.direction == 1
                      else c.N - c.margin - c.stimulus_width)
    motion_steps = cycles * period_steps
    total_steps = pre_steps + motion_steps + post_steps
    actual_q = velocity * c.tau_ce / c.stimulus_width
    amplitude = (750.0 / c.pulse_width_ms if c.adjust_power else c.power)
    bin_steps = max(1, int(round(c.bin_ms / c.dt)))
    n_bins = (total_steps + bin_steps - 1) // bin_steps

    truth_start = np.empty(cycles, np.int32)
    truth_end = np.empty(cycles, np.int32)
    stimulus_center = np.empty(cycles, np.float64)
    for cycle in range(cycles):
        first_step = cycle * period_steps
        last_step = first_step + pulse_steps - 1
        first_pos = left_start + c.direction * velocity * first_step * c.dt
        last_pos = left_start + c.direction * velocity * last_step * c.dt
        if c.direction < 0:
            first_left = int(math.ceil(first_pos))
            last_left = int(math.ceil(last_pos))
        else:
            first_left = int(math.floor(first_pos))
            last_left = int(math.floor(last_pos))
        truth_start[cycle] = max(0, min(first_left, last_left))
        truth_end[cycle] = min(c.N, max(first_left, last_left) + c.stimulus_width)
        midpoint_step = first_step + (pulse_steps - 1) / 2.0
        midpoint_left = left_start + c.direction * velocity * midpoint_step * c.dt
        stimulus_center[cycle] = midpoint_left + (c.stimulus_width - 1) / 2.0

    return {
        'period_steps': period_steps, 'pulse_steps': pulse_steps,
        'pre_steps': pre_steps, 'post_steps': post_steps,
        'motion_steps': motion_steps, 'total_steps': total_steps,
        'cycles': cycles, 'velocity': velocity, 'actual_q': actual_q,
        'left_start': left_start, 'distance': distance,
        'amplitude': amplitude, 'bin_steps': bin_steps, 'n_bins': n_bins,
        'truth_start': truth_start, 'truth_end': truth_end,
        'stimulus_center': stimulus_center,
    }


@njit(fastmath=True, cache=True)
def _run_sparse_input_kernel(current, dt, tau_ce, g_ce, tau_m, rest, threshold,
                             reset, offsets, weights, voltage, agent,
                             previous_spikes, t_ref):
    """Diagnostic kernel retaining histories for reference equivalence tests."""
    num_steps, N = current.shape
    voltage_history = np.zeros((num_steps, N), np.float32)
    agent_history = np.zeros((num_steps, N), np.float32)
    spike_train = np.zeros((num_steps, N), np.bool_)
    refractory = np.zeros(N, np.int32)
    ref_steps = int(t_ref / dt)
    decay = 1.0 - dt / tau_ce
    scale = dt / tau_m
    for i in range(num_steps):
        if g_ce != 0.0:
            for source in range(N):
                if previous_spikes[source] > 0:
                    for k in range(len(offsets)):
                        target = source + offsets[k]
                        if 0 <= target < N:
                            agent[target] += weights[k]
        for n in range(N):
            voltage_history[i, n] = voltage[n]
            agent_history[i, n] = agent[n]
            agent[n] *= decay
            if refractory[n] > 0:
                refractory[n] -= 1
                voltage[n] = reset[n]
                previous_spikes[n] = 0
            else:
                voltage[n] += (-(voltage[n] - rest[n]) + current[i, n]
                               + g_ce * agent[n]) * scale
                if voltage[n] >= threshold[n]:
                    voltage[n] = reset[n]
                    previous_spikes[n] = 1
                    refractory[n] = ref_steps
                else:
                    previous_spikes[n] = 0
            spike_train[i, n] = previous_spikes[n]
    return voltage_history, agent_history, spike_train


def run_sparse_reference_input(current, dt=0.05, neighbor_radius=3.5,
                               spread='equal', tau_ce=220.0, g_ce=0.22,
                               tau_m=20.0, v_rest=-65.0, v_spread=10.0,
                               vary_thresh=True, t_ref=2.0, seed=0):
    """Run predetermined input through the sparse kernel for validation."""
    current = np.asarray(current, dtype=np.float64)
    if current.ndim != 2:
        raise ValueError('current must have shape (steps, neurons)')
    N = current.shape[1]
    rng = np.random.RandomState(seed)
    voltage = (np.ones(N, np.float32) * v_rest
               + 2 * (rng.random(N).astype(np.float32) - 0.5) * v_spread)
    rest = voltage.copy()
    if vary_thresh:
        threshold = voltage + (0.5 + rng.random(N).astype(np.float32)) * 25.0
    else:
        threshold = voltage + 25.0
    reset = voltage - 10.0
    offsets, weights = local_coupling(neighbor_radius, spread)
    return _run_sparse_input_kernel(
        current, dt, tau_ce, g_ce, tau_m, rest, threshold, reset,
        offsets, weights, voltage, np.zeros(N, np.float32),
        np.zeros(N, np.float32), t_ref)


@njit(fastmath=True, cache=True)
def _run_moving_kernel(N, total_steps, dt, pre_steps, motion_steps,
                       period_steps, pulse_steps, left_start, velocity, direction,
                       stimulus_width, recruitment_probability,
                       background_probability, background_power, amplitude,
                       tau_ce, g_ce, tau_m, rest, threshold, reset, t_ref,
                       offsets, weights, stimulus_seed, truth_start, truth_end,
                       stimulus_center, bin_steps, n_bins):
    cycles = len(truth_start)
    cycle_metrics = np.full((cycles, 11), np.nan, np.float64)
    cycle_counts = np.zeros(N, np.int32)
    cycle_behind = np.zeros(cycles, np.int64)
    cycle_ahead = np.zeros(cycles, np.int64)
    bin_spikes = np.zeros(n_bins, np.int64)
    bin_agent_total = np.zeros(n_bins, np.float64)
    bin_agent_centroid = np.full(n_bins, np.nan, np.float64)
    bin_time_ms = np.zeros(n_bins, np.float64)
    voltage = rest.copy()
    agent = np.zeros(N, np.float32)
    previous_spikes = np.zeros(N, np.float32)
    refractory = np.zeros(N, np.int32)
    ref_steps = int(t_ref / dt)
    decay = 1.0 - dt / tau_ce
    scale = dt / tau_m
    background_events = 0
    recruited_events = 0
    np.random.seed(stimulus_seed)

    for i in range(total_steps):
        if g_ce != 0.0:
            for source in range(N):
                if previous_spikes[source] > 0:
                    for k in range(len(offsets)):
                        target = source + offsets[k]
                        if 0 <= target < N:
                            agent[target] += weights[k]

        moving = pre_steps <= i < pre_steps + motion_steps
        cycle = -1
        pulse = False
        left = 0
        if moving:
            local_step = i - pre_steps
            cycle = local_step // period_steps
            phase = local_step - cycle * period_steps
            pulse = phase < pulse_steps
            position = left_start + direction * velocity * local_step * dt
            left = (int(math.ceil(position)) if direction < 0
                    else int(math.floor(position)))
            if left < 0:
                left = 0
            if left + stimulus_width > N:
                left = N - stimulus_width

        step_spikes = 0
        for n in range(N):
            external = 0.0
            if np.random.random() < background_probability:
                external = background_power
                background_events += 1
            if pulse and left <= n < left + stimulus_width:
                recruited = (recruitment_probability >= 1.0
                             or np.random.random() < recruitment_probability)
                if recruited:
                    external = amplitude
                    recruited_events += 1

            agent[n] *= decay
            if refractory[n] > 0:
                refractory[n] -= 1
                voltage[n] = reset[n]
                previous_spikes[n] = 0
            else:
                voltage[n] += (-(voltage[n] - rest[n]) + external
                               + g_ce * agent[n]) * scale
                if voltage[n] >= threshold[n]:
                    voltage[n] = reset[n]
                    previous_spikes[n] = 1
                    refractory[n] = ref_steps
                else:
                    previous_spikes[n] = 0

            if previous_spikes[n] > 0:
                step_spikes += 1
                if cycle >= 0:
                    cycle_counts[n] += 1
                    if n < left:
                        if direction >= 0:
                            cycle_behind[cycle] += 1
                        else:
                            cycle_ahead[cycle] += 1
                    elif n >= left + stimulus_width:
                        if direction >= 0:
                            cycle_ahead[cycle] += 1
                        else:
                            cycle_behind[cycle] += 1

        bin_index = i // bin_steps
        bin_spikes[bin_index] += step_spikes

        end_cycle = (moving and
                     (i - pre_steps + 1) % period_steps == 0)
        if end_cycle:
            start = truth_start[cycle]
            end = truth_end[cycle]
            tp = fp = fn = 0
            total_count = 0
            target_count = 0
            weighted = 0.0
            weighted_square = 0.0
            for n in range(N):
                count = cycle_counts[n]
                predicted = count > 0
                actual = start <= n < end
                if predicted and actual:
                    tp += 1
                elif predicted:
                    fp += 1
                elif actual:
                    fn += 1
                if count > 0:
                    total_count += count
                    weighted += n * count
                    weighted_square += n * n * count
                    if actual:
                        target_count += count
                cycle_counts[n] = 0
            denominator = tp + fp + fn
            cycle_metrics[cycle, 0] = tp / denominator if denominator else 0.0
            if total_count > 0:
                centroid = weighted / total_count
                variance = max(0.0, weighted_square / total_count - centroid * centroid)
                cycle_metrics[cycle, 1] = centroid
                cycle_metrics[cycle, 2] = centroid - stimulus_center[cycle]
                cycle_metrics[cycle, 3] = (direction * (stimulus_center[cycle] - centroid)
                                            if direction != 0 else np.nan)
                cycle_metrics[cycle, 4] = math.sqrt(variance)
            cycle_metrics[cycle, 5] = total_count
            cycle_metrics[cycle, 6] = target_count
            cycle_metrics[cycle, 7] = cycle_behind[cycle]
            cycle_metrics[cycle, 8] = cycle_ahead[cycle]
            off_target = cycle_behind[cycle] + cycle_ahead[cycle]
            cycle_metrics[cycle, 9] = ((cycle_behind[cycle] - cycle_ahead[cycle])
                                        / off_target if off_target else 0.0)
            cycle_metrics[cycle, 10] = end - start

        end_bin = ((i + 1) % bin_steps == 0 or i + 1 == total_steps)
        if end_bin:
            total_agent = 0.0
            weighted_agent = 0.0
            for n in range(N):
                total_agent += agent[n]
                weighted_agent += n * agent[n]
            bin_agent_total[bin_index] = total_agent
            if total_agent > 0:
                bin_agent_centroid[bin_index] = weighted_agent / total_agent
            bin_time_ms[bin_index] = (i + 1) * dt

    return (cycle_metrics, bin_time_ms, bin_spikes, bin_agent_total,
            bin_agent_centroid, background_events, recruited_events)


def simulate_moving(config, include_provenance=True):
    """Run one compact moving-stimulus simulation and return arrays + metadata."""
    setup = prepare_moving_config(config)
    c = config
    rng = np.random.RandomState(c.population_seed)
    rest = (np.ones(c.N, np.float32) * c.v_rest
            + 2 * (rng.random(c.N).astype(np.float32) - 0.5) * c.v_spread)
    if c.vary_thresh:
        threshold = rest + (0.5 + rng.random(c.N).astype(np.float32)) * 25.0
    else:
        threshold = rest + 25.0
    reset = rest - 10.0
    offsets, weights = local_coupling(c.neighbor_radius, c.CE_spread)
    outputs = _run_moving_kernel(
        c.N, setup['total_steps'], c.dt, setup['pre_steps'], setup['motion_steps'],
        setup['period_steps'], setup['pulse_steps'], setup['left_start'],
        setup['velocity'], c.direction, c.stimulus_width,
        c.recruitment_probability, c.background_probability, c.background_power,
        setup['amplitude'], c.tau_ce, c.g_ce, c.tau_m, rest, threshold, reset,
        c.t_ref, offsets, weights, c.stimulus_seed, setup['truth_start'],
        setup['truth_end'], setup['stimulus_center'], setup['bin_steps'],
        setup['n_bins'])
    (cycle_metrics, bin_time, bin_spikes, bin_agent, bin_agent_centroid,
     background_events, recruited_events) = outputs
    metadata = asdict(c)
    metadata.update({
        key: value for key, value in setup.items()
        if key not in ('truth_start', 'truth_end', 'stimulus_center')
    })
    metadata.update({
        'background_events': int(background_events),
        'recruited_events': int(recruited_events),
        'cycle_columns': CYCLE_COLUMNS,
    })
    if include_provenance:
        metadata.update({
            'git_revision': _git_revision(),
            'python': platform.python_version(),
            'numpy': np.__version__, 'numba': numba.__version__,
        })
    return {
        'cycle_metrics': cycle_metrics,
        'cycle_time_ms': c.pre_ms + (np.arange(setup['cycles']) + 0.5)
                         * setup['period_steps'] * c.dt,
        'stimulus_center': setup['stimulus_center'],
        'truth_start': setup['truth_start'], 'truth_end': setup['truth_end'],
        'bin_time_ms': bin_time, 'bin_spikes': bin_spikes,
        'bin_agent_total': bin_agent,
        'bin_agent_centroid': bin_agent_centroid,
        'metadata': metadata,
    }
