"""Summarize completed moving-stimulus runs with paired CE comparisons."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


METRICS = ('mean_iou', 'median_trailing_lag', 'mean_response_width',
           'mean_asymmetry', 'detection_fraction', 'mean_total_spikes',
           'wake_tau_ms', 'post_spikes', 'post_agent_ratio', 'final_agent')


def _safe_mean(values):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    return float(np.mean(values)) if len(values) else float('nan')


def _safe_median(values):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    return float(np.median(values)) if len(values) else float('nan')


def _longest_false_run(active):
    longest = current = 0
    for value in active:
        if value:
            current = 0
        else:
            current += 1
            longest = max(longest, current)
    return longest


def run_summary(path):
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data['metadata_json']))
        cycle = data['cycle_metrics']
        bin_time = data['bin_time_ms']
        bin_agent = data['bin_agent_total']
        bin_spikes = data['bin_spikes']
    columns = {name: i for i, name in enumerate(metadata['cycle_columns'])}
    detected = cycle[:, columns['target_spikes']] > 0
    movement_end = (metadata['pre_ms']
                    + metadata['motion_steps'] * metadata['dt'])
    post = (bin_time > movement_end) & np.isfinite(bin_agent) & (bin_agent > 0)
    wake_tau = float('nan')
    if np.count_nonzero(post) >= 3:
        x = bin_time[post] - movement_end
        slope = np.polyfit(x, np.log(bin_agent[post]), 1)[0]
        if slope < 0:
            wake_tau = float(-1 / slope)
    post_indices = np.flatnonzero(bin_time > movement_end)
    post_agent_ratio = float('nan')
    if len(post_indices) and bin_agent[post_indices[0]] > 0:
        post_agent_ratio = float(bin_agent[post_indices[-1]]
                                 / bin_agent[post_indices[0]])
    return {
        'run_id': metadata['run_id'], 'regime': metadata['regime'],
        'ce_label': metadata['ce_label'], 'speed_q': metadata['speed_q'],
        'actual_q': metadata['actual_q'], 'direction': metadata['direction'],
        'population_seed': metadata['population_seed'], 'N': metadata['N'],
        'cycles': metadata['cycles'],
        'elapsed_path': str(path),
        'mean_iou': _safe_mean(cycle[:, columns['spatial_iou']]),
        'median_trailing_lag': _safe_median(cycle[:, columns['trailing_lag']]),
        'median_centroid_error': _safe_median(cycle[:, columns['centroid_error']]),
        'mean_response_width': _safe_mean(cycle[:, columns['response_width']]),
        'mean_asymmetry': _safe_mean(cycle[:, columns['asymmetry']]),
        'detection_fraction': float(np.mean(detected)),
        'longest_missed_cycles': _longest_false_run(detected),
        'mean_total_spikes': _safe_mean(cycle[:, columns['total_spikes']]),
        'mean_target_spikes': _safe_mean(cycle[:, columns['target_spikes']]),
        'wake_tau_ms': wake_tau,
        'post_spikes': int(np.sum(bin_spikes[post_indices])),
        'post_agent_ratio': post_agent_ratio,
        'final_agent': float(bin_agent[-1]),
    }


def _write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired_rows(rows):
    groups = {}
    for row in rows:
        key = (row['regime'], row['speed_q'], row['direction'],
               row['population_seed'], row['N'])
        groups.setdefault(key, {})[row['ce_label']] = row
    output = []
    for key, conditions in groups.items():
        if 'off' not in conditions:
            continue
        for label in ('ce7', 'ce13'):
            if label not in conditions:
                continue
            baseline, treatment = conditions['off'], conditions[label]
            record = {
                'regime': key[0], 'speed_q': key[1], 'direction': key[2],
                'population_seed': key[3], 'N': key[4], 'ce_label': label,
            }
            for metric in METRICS:
                record[f'delta_{metric}'] = treatment[metric] - baseline[metric]
            output.append(record)
    return output


def grouped_statistics(rows, paired=False, bootstrap_samples=5000):
    groups = {}
    for row in rows:
        key = (row['N'], row['regime'], row['speed_q'], row['ce_label'])
        groups.setdefault(key, []).append(row)
    rng = np.random.RandomState(20261202)
    output = []
    metric_names = ([f'delta_{metric}' for metric in METRICS]
                    if paired else list(METRICS))
    for key, members in sorted(groups.items()):
        record = {'N': key[0], 'regime': key[1], 'speed_q': key[2],
                  'ce_label': key[3], 'n_runs': len(members)}
        for metric in metric_names:
            values = np.array([member[metric] for member in members], float)
            values = values[np.isfinite(values)]
            if not len(values):
                continue
            means = np.empty(bootstrap_samples)
            for i in range(bootstrap_samples):
                means[i] = np.mean(rng.choice(values, len(values), replace=True))
            record[metric] = {
                'mean': float(np.mean(values)),
                'sd': float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                'median': float(np.median(values)),
                'bootstrap_mean_ci95': [float(x) for x in np.quantile(means, [.025, .975])],
            }
        output.append(record)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('results/moving'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    destination = args.output or args.input
    paths = sorted((args.input / 'runs').glob('*.npz'))
    if not paths:
        parser.error(f'no run files found under {args.input / "runs"}')
    rows = [run_summary(path) for path in paths]
    pairs = paired_rows(rows)
    destination.mkdir(parents=True, exist_ok=True)
    _write_csv(destination / 'moving_runs.csv', rows)
    _write_csv(destination / 'moving_pairs.csv', pairs)
    summary = {
        'run_count': len(rows), 'paired_comparison_count': len(pairs),
        'condition_statistics': grouped_statistics(rows),
        'paired_statistics': grouped_statistics(pairs, paired=True),
    }
    (destination / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f'Summarized {len(rows)} runs and {len(pairs)} pairs under {destination}')


if __name__ == '__main__':
    main()
