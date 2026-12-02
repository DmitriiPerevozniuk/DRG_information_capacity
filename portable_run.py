"""Configurable command-line runner for local or remote Linux machines."""

import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys

import numba
import numpy as np

from model import LIF_with_CE


def memory_estimate(N, steps):
    """Estimate persistent model arrays; return bytes before temporary overhead."""
    # voltage + agent histories (2*float32), spikes (bool), current + noise
    # (2*float64), dense float32 connectivity, and small state vectors.
    return steps * N * (2 * 4 + 1 + 2 * 8) + N * N * 4 + N * 40


def available_memory():
    """Read Linux MemAvailable when possible; return None elsewhere."""
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def git_revision():
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], text=True,
            stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.SubprocessError):
        return 'unknown'


def human_bytes(value):
    for unit in ('B', 'KiB', 'MiB', 'GiB', 'TiB'):
        if value < 1024 or unit == 'TiB':
            return f'{value:.2f} {unit}'
        value /= 1024


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--N', type=int, default=400)
    parser.add_argument('--T', type=float, default=2000.0, help='Duration (ms)')
    parser.add_argument('--dt', type=float, default=0.05, help='Time step (ms)')
    parser.add_argument('--neighbor-radius', type=float, default=3.5)
    parser.add_argument('--spread', choices=('equal', 'gaussian'), default='equal')
    parser.add_argument('--tau-ce', type=float, default=220.0)
    parser.add_argument('--g-ce', type=float, default=0.22)
    parser.add_argument('--target-start', type=int)
    parser.add_argument('--target-end', type=int)
    parser.add_argument('--stim-start', type=float, default=10.0)
    parser.add_argument('--stim-end', type=float)
    parser.add_argument('--frequency', type=float, default=50.0)
    parser.add_argument('--recruitment', type=float, default=0.75)
    parser.add_argument('--pulse-width', type=float, default=2.5)
    parser.add_argument('--background-probability', type=float, default=0.05)
    parser.add_argument('--background-power', type=float, default=10.0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--save', choices=('summary', 'spikes', 'full'), default='summary')
    parser.add_argument('--dry-run', action='store_true')
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.N <= 0 or args.T <= 0 or args.dt <= 0:
        parser.error('N, T and dt must be positive')
    steps = len(np.arange(0, args.T, args.dt))
    estimated = memory_estimate(args.N, steps)
    available = available_memory()
    print(f'Configuration: N={args.N}, steps={steps}, T={args.T} ms, dt={args.dt} ms')
    print(f'Persistent-array estimate: {human_bytes(estimated)}')
    print('Allow additional memory for temporary arrays, JIT compilation and Python.')
    if available is not None:
        print(f'Currently available system memory: {human_bytes(available)}')
        if estimated * 1.5 > available:
            print('WARNING: conservative requirement exceeds available memory.',
                  file=sys.stderr)
    print(f'Dense connectivity size: {human_bytes(args.N * args.N * 4)}')
    print('Runtime also scales poorly with N because the retained source kernel '
          'scans all targets for every spiking source.')
    if args.dry_run:
        return
    if args.output is not None and args.output.exists():
        parser.error(f'refusing to overwrite {args.output}')
    if args.save != 'summary' and args.output is None:
        parser.error('--output is required when --save is spikes or full')

    target_start = args.target_start if args.target_start is not None else int(0.175 * args.N)
    target_end = args.target_end if args.target_end is not None else int(0.825 * args.N)
    stim_end = args.stim_end if args.stim_end is not None else args.T
    result = LIF_with_CE(
        N=args.N, T=args.T, dt=args.dt,
        neighbor_radius=args.neighbor_radius, CE_spread=args.spread,
        tau_ce=args.tau_ce, g_ce=args.g_ce,
        neuron_interval=(target_start, target_end),
        time_stim=(args.stim_start, stim_end),
        mode='weak_periodic', freq=args.frequency, prob=args.recruitment,
        pulse_width_ms=args.pulse_width, adjust_power=True,
        background_noise=True, background_prob=args.background_probability,
        background_power=args.background_power, seed=args.seed,
        return_mask=True)
    time_axis, voltage, agent, spikes, current, noise = result
    metadata = {
        **vars(args), 'output': str(args.output) if args.output else None,
        'target_interval': [target_start, target_end],
        'stimulus_interval_ms': [args.stim_start, stim_end],
        'steps': steps, 'spike_count': int(spikes.sum()),
        'git_revision': git_revision(), 'python': platform.python_version(),
        'numpy': np.__version__, 'numba': numba.__version__,
    }
    print(json.dumps(metadata, indent=2, default=str))
    if args.output is None:
        return
    payload = {'metadata_json': np.array(json.dumps(metadata, default=str))}
    if args.save in ('spikes', 'full'):
        payload.update(time=time_axis, spikes=spikes)
    if args.save == 'full':
        payload.update(voltage=voltage, agent=agent, current=current, noise=noise)
    with args.output.open('xb') as stream:
        np.savez_compressed(stream, **payload)
    print(f'Saved {args.output}')


if __name__ == '__main__':
    main()
