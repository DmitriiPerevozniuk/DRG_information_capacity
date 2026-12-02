# Large-ganglion moving-stimulus experiment

## Purpose

This experiment extends the static DRG model to a stimulus moving across a much
larger one-dimensional ganglion. It is exploratory: the paper's information-
capacity argument does not require movement, but finite chemical-agent decay may
produce movement-specific lag, a trailing wake, and speed-dependent spatial blur.

The original `model.py` remains the reference implementation and is not modified
for this experiment. Moving simulations use a separate sparse, streaming engine
so that larger populations do not require dense connectivity or complete
time-by-neuron histories.

## Main design

- Population: **4,000 neurons** (10 times the paper model).
- Stimulus footprint: **260 adjacent neurons**, preserving the original absolute
  target size `[70, 330)` rather than preserving its fraction of the population.
- Path: the footprint's left edge moves from neuron 500 to neuron 3,240, leaving
  500-neuron margins at both ends.
- Time step: **0.05 ms**.
- Stimulation: **50 Hz weak-periodic**, 2.5 ms pulses.
- Pulse amplitude: **300**, preserving `75 × 10 ms = 300 × 2.5 ms`.
- Chemical parameters: `tau_ce = 220 ms`, `g_ce = 0.22`.
- Absolute refractory period: 2 ms.
- Population heterogeneity and voltage update match the released reference model.

Pulses begin at movement onset. Movement duration is rounded to a whole number
of 20 ms cycles and the actual speed is adjusted slightly, ensuring that the
first and last pulses are complete. This avoids the boundary-pulse artifact found
in the intended-mask analysis.

Each moving run contains 220 ms of background-only equilibration, the complete
traversal, and 440 ms after movement to observe decay of the chemical wake.

## Speeds

Speed is expressed as the number of 260-neuron stimulus widths traversed during
one chemical decay constant:

```text
q = velocity × tau_ce / stimulus_width
```

The main conditions are `q = 0` (static), `0.5`, `1`, and `2`.

| Target q | Approximate speed | Approximate traversal time |
|---:|---:|---:|
| 0 | static | 2,000 ms active period |
| 0.5 | 0.59 neurons/ms | 4,640 ms |
| 1 | 1.18 neurons/ms | 2,320 ms |
| 2 | 2.36 neurons/ms | 1,160 ms |

Exact values and cycle counts are saved in every output record.

## Conditions and replication

Two input regimes are used:

| Regime | Recruitment probability | Background probability | Background power |
|---|---:|---:|---:|
| Ideal | 1.0 | 0.05 | 10 |
| Noisy | 0.75 | 0.25 | 10 |

Three coupling conditions are paired against identical populations and stimuli:

1. CE disabled with `g_ce = 0`.
2. Equal CE extending 7 neurons to each side.
3. Equal CE extending 13 neurons to each side.

Moving conditions are run left-to-right and right-to-left. Five seeds are used
for each combination. Static controls have no direction. The complete design is:

```text
2 regimes × 3 moving speeds × 3 CE conditions × 2 directions × 5 seeds = 180
2 regimes × 1 static condition × 3 CE conditions × 5 seeds              = 30
Total                                                                    = 210 runs
```

Population and stimulus seeds are paired across CE conditions, so CE effects are
calculated within matched runs rather than between unrelated random simulations.

## Ground truth and measurements

Ground truth is an explicit boolean **intended moving-stimulus mask**. It does not
depend on whether stochastic afferent recruitment succeeded.

Metrics are calculated for each complete 20 ms stimulation cycle:

- Spatial IOU between the intended footprint swept during the pulse and neurons
  that spike during the cycle.
- Response centroid and signed localization lag. Positive signed lag means the
  response trails the stimulus in either movement direction.
- Spatial response width (spike-weighted standard deviation).
- Spike counts within the intended footprint.
- Off-target spikes ahead of and behind the moving footprint.
- Front/back asymmetry:

  ```text
  (behind - ahead) / (behind + ahead)
  ```

- Fraction of cycles with a response in the intended footprint and longest run
  of missed cycles.

Ten-millisecond summary bins record total spikes, total chemical concentration,
and the chemical centroid. Post-movement bins are used to estimate wake decay.

Temporal IOU from the paper is not the primary moving metric because a global
network response does not establish whether the moving target was localized.

## Primary comparisons

For every seed, direction, speed, and regime, calculate paired differences
between each CE condition and `g_ce = 0`:

- Mean spatial IOU.
- Median signed lag in neurons and equivalent lag in milliseconds.
- Response-width inflation relative to the 260-neuron footprint.
- Trailing-versus-leading asymmetry.
- Detection continuity.
- Post-movement wake magnitude and fitted decay.

Direction-reversed runs must mirror one another statistically. A persistent
difference after sign normalization indicates implementation or boundary bias.

## Expected interpretation

- Slow motion may preserve the static spatial gap-filling benefit of CE.
- Intermediate motion may retain that benefit while creating a measurable wake.
- Fast motion or a larger CE radius may increase trailing activity, centroid lag,
  and spatial width enough to reduce instantaneous localization accuracy.
- The general information-capacity conclusion may remain unchanged even if these
  movement-specific dynamical effects are present.

## Reproduction and outputs

Implementation is provided by `moving_model.py`, `moving_experiment.py`, and
`summarize_moving.py`. Results include source revision, dependency versions, all
parameters, seeds, and per-run status.

Run the pilot:

```sh
python moving_experiment.py --mode pilot --jobs 4
python summarize_moving.py --input results/moving
```

Benchmark the longest main condition before selecting a worker count:

```sh
/usr/bin/time -v python moving_experiment.py --mode benchmark --jobs 1
```

Launch or resume the main study:

```sh
python moving_experiment.py --mode main --jobs WORKERS
python summarize_moving.py --input results/moving
```

Every run is saved atomically. Repeating a launch skips valid completed run IDs.

Generated outputs belong under `results/moving/` and are excluded from Git.
Final aggregate tables are small enough to preserve separately if desired.

## Scaling note

The sparse engine updates only local CE neighbors and stores cycle/bin summaries
rather than full voltage, agent, current, and spike matrices. Sparse event storage
could be added later for selected diagnostic runs, but is deliberately disabled
for the 210-run study.
