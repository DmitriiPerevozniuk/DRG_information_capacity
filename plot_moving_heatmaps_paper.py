"""Render full moving IOU maps in the style used by the paper notebooks.

The source matrices are never modified. Plotting follows graphs_forpaper.ipynb:
default Matplotlib/viridis, a 15x5 canvas, origin='lower', aspect=0.2,
frequency ticks every four cells, parameter ticks every six cells, 300 dpi, and
the notebook's forward/backward exponential smoothing with alpha=0.5 along the
frequency axis.
"""

import argparse
from pathlib import Path

import numpy as np


PANELS = (
    ('ideal_ce7', 'ideal', 7),
    ('noisy_ce7', 'noisy', 7),
    ('ideal_ce13', 'ideal', 13),
    ('noisy_ce13', 'noisy', 13),
)


def exponential_estimate(measurements, alpha=0.5):
    """Match the notebook's expo_estimation along axis zero."""
    result = np.array(measurements, dtype=np.float64, copy=True)
    for i in range(1, len(result)):
        result[i] = result[i - 1] + alpha * (result[i] - result[i - 1])
    return result


def double_exponential_estimate(measurements, alpha=0.5):
    """Match double_expest: forward smoothing followed by reverse smoothing."""
    forward = exponential_estimate(measurements, alpha)
    return np.flip(exponential_estimate(np.flip(forward, axis=0), alpha), axis=0)


def smooth_frequency(matrix, alpha=0.5):
    """Smooth a speed-by-frequency matrix along frequency, as in the paper."""
    return double_exponential_estimate(np.asarray(matrix).T, alpha).T


def _set_ticks(axis, frequencies, speeds, x_step=4, y_step=6):
    x_indices = np.arange(0, len(frequencies), x_step)
    y_indices = np.arange(0, len(speeds), y_step)
    axis.set_xticks(x_indices, np.round(frequencies[x_indices]).astype(int))
    axis.set_yticks(y_indices, np.round(speeds[y_indices], 2))
    axis.set_xlabel('frequency, Hz')
    axis.set_ylabel(r'stimulus speed, $q$ (widths per $\tau_{CE}$)')


def _title(regime, radius):
    return (f'IOU in spatial domain with varying frequencies and stimulus speeds '
            f'({regime} input, CE radius {radius})\n'
            'relative to model with no CE')


def plot_single(plt, matrix, frequencies, speeds, regime, radius, destination):
    plt.style.use('default')
    figure = plt.figure(figsize=(15, 5))
    axis = figure.add_subplot(111)
    image = axis.imshow(matrix, origin='lower', aspect=0.2)
    axis.set_title(_title(regime, radius))
    _set_ticks(axis, frequencies, speeds)
    figure.colorbar(image, ax=axis, label='IOU score')
    figure.savefig(destination.with_suffix('.png'), dpi=300,
                   bbox_inches='tight', facecolor='white')
    figure.savefig(destination.with_suffix('.svg'),
                   bbox_inches='tight', facecolor='white')
    plt.close(figure)


def plot_combined(plt, matrices, frequencies, speeds, destination):
    plt.style.use('default')
    figure, axes = plt.subplots(2, 2, figsize=(20, 11), constrained_layout=True)
    for axis, (key, regime, radius) in zip(axes.ravel(), PANELS):
        image = axis.imshow(matrices[key], origin='lower', aspect=0.2)
        axis.set_title(f'{regime.capitalize()} input, CE radius {radius}')
        _set_ticks(axis, frequencies, speeds, x_step=8, y_step=12)
        figure.colorbar(image, ax=axis, label='IOU score', shrink=0.9)
    figure.suptitle('IOU in spatial domain with varying frequencies and '
                    'stimulus speeds\nrelative to model with no CE', fontsize=16)
    figure.savefig(destination.with_suffix('.png'), dpi=300,
                   bbox_inches='tight', facecolor='white')
    figure.savefig(destination.with_suffix('.svg'),
                   bbox_inches='tight', facecolor='white')
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path,
                        help='relative_iou_heatmap_full.npz')
    parser.add_argument('--output', type=Path,
                        help='output directory (default: input directory)')
    parser.add_argument('--alpha', type=float, default=0.5)
    args = parser.parse_args()
    if not 0 < args.alpha <= 1:
        parser.error('--alpha must be in (0, 1]')
    output = args.output or args.input.parent
    output.mkdir(parents=True, exist_ok=True)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    with np.load(args.input, allow_pickle=False) as data:
        frequencies = data['frequencies_hz']
        speeds = data['speeds_q']
        matrices = {key: smooth_frequency(data[key], args.alpha)
                    for key, _, _ in PANELS}

    for key, regime, radius in PANELS:
        stem = output / f'moving_iou_{regime}_ce{radius}_paper'
        plot_single(plt, matrices[key], frequencies, speeds,
                    regime, radius, stem)
        print(f'Wrote {stem.with_suffix(".png")} and .svg')
    combined = output / 'moving_iou_full_paper_panels'
    plot_combined(plt, matrices, frequencies, speeds, combined)
    print(f'Wrote {combined.with_suffix(".png")} and .svg')


if __name__ == '__main__':
    main()
