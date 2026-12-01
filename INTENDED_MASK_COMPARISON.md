# Intended-stimulus-mask comparison

This analysis tests replacing the legacy cumulative-input threshold used to
construct IOU ground truth with an explicit intended-stimulus mask. It is
implemented separately in `intended_mask_comparison.py`; `model.py` and the
source notebooks are unchanged.

## Compared definitions

The legacy spatial ground truth classifies a neuron as stimulated within a
stimulation block when:

```python
sum(input_without_background[start:end, neuron]) >= 75
```

The proposed definition classifies every target neuron as stimulated during
every scheduled pulse, irrespective of stochastic recruitment failure:

```python
intended_mask[start:end, neuron].any()
```

Temporal blocks are likewise constructed from whether any element of the
intended mask is active. Both metrics are evaluated against the same spike train
from each simulation.

## Full noisy-condition map

The full frequency × CE-radius map from the notebook was rerun:

- 81 frequencies from 2 to 200 Hz.
- 120 equal-coupling radii from 0 to 59.5 neurons per side.
- 9,720 simulations in total.
- N = 400, T = 2,000 ms and dt = 0.05 ms.
- Target neuron indices `[70, 330)`.
- Weak-periodic stimulation with recruitment probability 0.75.
- Pulse width 2.5 ms and adjusted amplitude 300.
- `g_ce = 0.22` and `tau_ce = 220 ms`.
- Background probability 0.25 and amplitude 10.
- Seed 0, matching the deterministic notebook setup.

Results:

| Component | Changed raw cells | Maximum raw change | Maximum relative-map change |
|---|---:|---:|---:|
| Temporal IOU | 0 / 9,720 | 0 | 0 |
| Spatial IOU | 600 / 9,720 | 3.93479e-5 | 3.12826e-5 |

The mean absolute spatial change over the complete raw map was 7.42894e-7.
For the relative-to-radius-zero map it was 2.90556e-7. The largest raw change
was approximately 0.00393 percentage points and is visually negligible at the
scale of the paper maps.

Although 600 spatial map cells changed, the input ground truth differed at only
five frequencies. Each affected frequency propagates across all 120 CE radii:

| Frequency (Hz) | Boundary block (ms) | Intended neuron-window labels absent from legacy truth |
|---:|---:|---:|
| 98.525 | 1999.80–2000.00 | 1 |
| 101.0 | 1999.80–2000.00 | 1 |
| 130.7 | 10.00–10.15 | 3 |
| 150.5 | 1999.80–2000.00 | 1 |
| 197.525 | 1999.80–2000.00 | 1 |

There were no differences in the global stimulation timeline. All differences
arose in pulses clipped by the beginning or end of the simulation. Full 2.5 ms
pulses contain 50 recruitment opportunities per neuron, so complete failure at
probability 0.75 is effectively absent. A clipped three- or four-step pulse can
produce a small number of intended neurons with no realized input, which the
legacy input threshold excludes from ground truth.

The intended mask generally lowers spatial IOU: 552 changed cells decreased and
48 increased. If a missed intended neuron remains silent, the new definition
adds a false negative; if it spikes through network activity despite receiving
no direct input, the legacy false positive becomes a true positive. The
correction does not change the substantive map pattern or conclusions.

## Ideal-condition control

A representative 90-point grid using recruitment probability 1 and background
probability 0.05 produced exact equality for temporal and spatial IOU. With
recruitment probability 1, the realized and intended target sets coincide by
construction, so a full ideal-condition rerun is unnecessary.

## Reproduction

Representative subset:

```sh
python intended_mask_comparison.py --jobs 4
```

Full noisy map:

```sh
python intended_mask_comparison.py --full --jobs 4 \
  --output intended_mask_noisy_full.npz
```

The output contains the axes, raw legacy and intended IOU maps, raw differences,
relative-to-radius-zero maps and their differences. Generated `.npz` files are
excluded by `.gitignore`.

The lightweight comparison kernel was checked against `model.LIF_with_CE` at
low, middle and high frequency/radius combinations. Spike trains, external
input and background arrays were exactly equal in all checks.
