# Potentially affected experiments

This is a budgeted sensitivity analysis of replacing the legacy cumulative-input
ground truth with an intended-stimulus mask. It extends the full CE-range check
in `INTENDED_MASK_COMPARISON.md`. The model and original notebooks remain
unchanged.

The analysis ran 1,174 simulations in approximately seven minutes using four
processes. Old and corrected IOU were always calculated from the same spike
train. Results are deterministic at seed 0. Because some source code that
generated the older saved maps was overwritten during notebook development,
the two-dimensional experiments below are representative subsamples using the
documented paper settings, rather than attempts to regenerate every saved map
cell exactly.

## Coverage

1. **Experiment 1, frequency × CE range:** already tested over the complete
   81 × 120 noisy map (9,720 simulations). Maximum relative-map change was
   3.13e-5; temporal IOU was identical.
2. **Experiment 2, noise probability and amplitude:** nine of 81 frequency rows,
   eleven values across each full noise axis, with radius 0 versus equal CE
   radius 3.5 (the reported range of seven across both sides), recruitment 0.75
   and 2.5 ms pulses.
3. **Experiment 3, recruitment probability:** nine of 81 frequency rows and all
   21 recruitment probabilities from 0 to 1, radius 0 versus 3.5 and 2.5 ms
   pulses.
4. **Notebook's explicit 10 Hz recruitment sweeps:** every probability from 0
   to 0.98 in steps of 0.02, 8.5 ms pulses, and both equal and Gaussian radius-12
   coupling versus their radius-zero controls.
5. **Variable-pulse-width frequency sweep:** all 100 frequencies from 1 to 199 Hz,
   with pulse width decreasing linearly from 10 to 2.5 ms, radius 0 versus 3.5.
6. **Experiment 4 and mutual-information maps:** these use recruitment probability
   1. Their realized and intended masks coincide by construction; the prior
   90-point ideal-condition control confirmed exact equality.

## Results

### Experiment 2: noise sweeps

Temporal IOU and temporal CE gain were exactly unchanged in every sampled cell.

| Sweep | Max individual spatial-score change | Max spatial CE-gain change | Sign changes |
|---|---:|---:|---:|
| Noise probability | 1.63e-5 | 3.00e-6 | 0 |
| Noise amplitude | 1.63e-5 | 3.00e-6 | 0 |

The reported conclusion—negative temporal and positive spatial effects of CE—is
unaffected.

### Experiment 3: recruitment probability

This was the most plausible source of bias because the intended mask retains
neurons whose afferent recruitment failed. Across the 189 sampled map points:

- Maximum individual spatial IOU change: **3.60e-4**.
- Maximum spatial CE-gain change: **1.30e-4**.
- Mean absolute spatial CE-gain change: **9.61e-6**.
- Median spatial CE gain: **0.095105 legacy vs 0.095033 corrected**.
- Mean spatial CE gain: **0.083034 legacy vs 0.083025 corrected**.
- Temporal IOU and temporal CE gain: exactly unchanged.
- Spatial, temporal and combined CE-gain signs: no cells changed sign.

The largest relative change in an individual nonzero spatial score was about 8%,
but it occurred where the score itself was near zero. Absolute changes remained
small. The qualitative conclusions survive: CE produces a positive spatial gain,
a generally negative temporal gain, and the spatial benefit peaks at intermediate
recruitment.

At recruitment zero, the definitions are conceptually different but both return
IOU zero: the intended definition records false negatives, while the legacy
definition has no positive ground-truth cases and follows its zero-denominator
fallback. Equal numerical values therefore do not imply equal semantics.

The exact 10 Hz, 8.5 ms recruitment sweeps were identical under both definitions
at every tested probability for equal and Gaussian coupling. A full pulse contains
170 recruitment opportunities per neuron, and this frequency/pulse schedule does
not create the short clipped boundary pulses responsible for prior discrepancies.

### Variable pulse width

Temporal IOU was unchanged at all 100 frequencies. The largest individual spatial
change was **0.00485** at 7 Hz, caused by a pulse clipped to approximately 0.1 ms
at the simulation boundary. Despite that isolated absolute change:

- Maximum spatial CE-gain change: **3.59e-4**.
- Mean absolute spatial CE-gain change: **4.78e-6**.
- No spatial, temporal or combined CE-gain sign changed.

Thus, boundary alignment can visibly perturb an individual raw score, but did not
alter the CE comparison or conclusions. Excluding partial first/final pulses would
remove this artifact more directly than changing the ground-truth definition.

## Overall conclusion

The intended mask is methodologically preferable, particularly because it states
clearly whether failed afferent recruitment should count as a false negative.
Nevertheless, under the paper's pulse durations and parameter ranges, changing
the ground truth does not materially alter any tested map or substantive
conclusion. The only visible raw-score effect is associated with very short pulses
created accidentally at simulation boundaries. Experiments using genuinely
single-step/very-short pulses, or much lower recruitment with suprathreshold noise,
could show larger differences and should use an explicit intended mask from the
start.

## Reproduction

```sh
python affected_cases_comparison.py --jobs 4 \
  --output affected_cases_comparison.npz
```

The generated archive contains case names, coupling profiles, numerical settings,
and legacy/corrected temporal and spatial IOU. Generated NPZ files are ignored by
Git.
