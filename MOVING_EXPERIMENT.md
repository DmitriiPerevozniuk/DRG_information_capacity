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

## Results

The corrected margin-500 study completed all **210 runs** and **140 paired
CE-minus-off comparisons** with no failures. Values below are means of paired
run-level differences. Brackets are 95% bootstrap confidence intervals for the
mean; cycles were not treated as independent replicates.

### Spatial localization

| Regime | q | Radius 7: ΔIOU | Radius 13: ΔIOU |
|---|---:|---:|---:|
| Ideal | 0 static | +0.1140 [0.1045, 0.1236] | +0.0043 [-0.0061, 0.0129] |
| Ideal | 0.5 | -0.0219 [-0.0262, -0.0178] | -0.6215 [-0.6244, -0.6189] |
| Ideal | 1 | +0.0483 [0.0461, 0.0506] | -0.5885 [-0.5922, -0.5850] |
| Ideal | 2 | +0.0689 [0.0671, 0.0705] | -0.1547 [-0.1762, -0.1339] |
| Noisy | 0 static | +0.2738 [0.2659, 0.2848] | +0.1683 [0.1556, 0.1846] |
| Noisy | 0.5 | +0.0553 [0.0505, 0.0602] | -0.4543 [-0.4583, -0.4502] |
| Noisy | 1 | +0.0919 [0.0899, 0.0940] | -0.4284 [-0.4332, -0.4232] |
| Noisy | 2 | +0.0698 [0.0687, 0.0710] | -0.1009 [-0.1262, -0.0764] |

Radius 7 therefore retained the static gap-filling benefit and usually improved
moving localization. Its exception was slow ideal motion, where the wake reduced
IOU slightly. Radius 13 improved static noisy localization but degraded every
moving condition, often dramatically.

### Trailing lag and wake

| Regime | q | Radius 7: added trailing lag (neurons) | Radius 13: added trailing lag (neurons) |
|---|---:|---:|---:|
| Ideal | 0.5 | 30.5 | 777.4 |
| Ideal | 1 | 11.7 | 772.6 |
| Ideal | 2 | 3.3 | 150.6 |
| Noisy | 0.5 | 46.8 | 785.6 |
| Noisy | 1 | 18.1 | 784.4 |
| Noisy | 2 | 4.2 | 215.8 |

The radius-7 wake became shorter as speed increased. It caused only modest
post-movement activity: approximately 546–779 spikes at `q=0.5`, 66–77 at
`q=1`, and essentially none at `q=2` over the 440 ms observation period.

Radius 13 behaved qualitatively differently. At `q=0.5`, it produced about
273,000–276,000 post-movement spikes and ended with total agent concentration of
about 3.68–3.72 million. Agent concentration increased rather than decayed over
the post-period (final/initial post-agent ratio greater than one). The same
self-sustaining behavior occurred at `q=1`, with about 218,000–221,000 post
spikes. Consequently, a simple exponential wake-decay constant is not meaningful
in these conditions: local CE feedback has entered a persistent active state.

All main conditions had a target-detection fraction of 1.0. CE changed **where**
the response occurred, not whether an event was detected. Direction-normalized
left/right results were broadly symmetric; the largest variation was confined to
the unstable radius-13 `q=2` condition.

### Interpretation

- Moderate local coupling (radius 7) can fill spatial gaps without destroying a
  moving representation, especially for noisy input and `q≥1`.
- The same finite chemical lifetime creates a speed-dependent trailing cost,
  strongest during slow motion.
- Doubling the coupling radius is not a benign increase in smoothing. Radius 13
  crosses into recurrent, self-sustaining trailing activity under these model
  parameters and ceases to localize the moving footprint reliably.
- These findings add a movement-specific stability constraint to the static
  information-capacity result; they do not by themselves invalidate the original
  static conclusion.

### Result provenance

The final outputs are in `results/moving_v2/` on `lift4` and in the local recovery
copy `moving_results_lift4_v2/`. A preliminary margin-400 set is intentionally
preserved separately, but must not be used as the final experiment. The mismatch
was corrected before scientific reporting.

## Speed-by-frequency heatmaps

A follow-up sweep crossed nine target speeds (`q = 0, 0.25, ..., 2`) with nine
representative frequencies from the paper's 81-point 2–200 Hz grid. It retained
N=4,000, width=260, margin=500, both regimes, both moving directions, and five
paired seeds. Relative IOU follows the paper-map convention:

```text
relative IOU = mean spatial IOU with CE - mean spatial IOU with CE disabled
```

The 4,590-run sweep completed on `lift4` in 229 seconds with 96 workers and no
failures. The worker times sum to 21,767 seconds (6.05 serial CPU-hours). Outputs:

- `results/moving_heatmaps/relative_iou_heatmaps.svg`: annotated four-panel
  heatmap for ideal/noisy input and radii 7/13.
- `relative_iou_heatmap.csv`: cell means, run-level SDs, paired sample sizes, and
  realized speed after cycle alignment.
- `relative_iou_heatmap.npz`: compact matrices and axes.
- `manifest.json` and `runs/`: complete checkpoint/provenance record.

The main pattern is a speed-frequency stability boundary. Static CE becomes more
beneficial as frequency rises. Radius 7 improves moving IOU at low-to-moderate
frequency, but high-frequency stimulation accumulates enough trailing activity
to make the effect negative, first for slow motion and then progressively for
faster motion. Radius 13 is strongly detrimental for almost all moving stimuli
above the lowest-frequency edge. Faster motion shifts the radius-7 beneficial
region toward higher frequency.

Speeds shown on the heatmap are target q values. Movement remains aligned to
complete stimulation cycles, so realized q varies with frequency. The largest
absolute target-realized difference is 0.318 at the coarse 2 Hz edge; differences
are smaller at higher frequencies. Realized q is recorded in the CSV and every
run file.

### Full-resolution heatmaps

The final paper-resolution replacement uses **81 frequencies × 120 moving
speeds** (`q=0.25–2.0`) for each input regime. Static `q=0` is intentionally kept
outside this continuous moving-speed axis and remains in the main experiment.
With CE off/radius 7/radius 13, five seeds, and both directions, the calculation
contains:

```text
19,440 parameter cells × 30 simulations per cell = 583,200 simulations
```

All 19,440 cells completed with zero failures. The run used 112 workers for the
first 3,590 cells, but the hotter EPYC socket reached 95.4 C. It was checkpointed
and resumed safely with 80 workers. Active wall time was approximately 8 hours
29 minutes: about 1 hour 1 minute in the first phase and 7 hours 28 minutes after
resuming. At 80 workers, measured worker time was 594.7 CPU-hours; including the
first phase, total compute is estimated at approximately 705 CPU-hours.

Validation found four complete 120×81 matrices with no missing/non-finite cells,
38,880 aggregate CSV rows, ten paired runs per relative-IOU estimate, 19,440
valid atomic checkpoints, and no temporary files. All generated SVGs parse as
valid XML.

The full map confirms a speed-frequency stability boundary. The table gives the
highest sampled frequency with positive mean CE-minus-off IOU at representative
target speeds:

| Target q | Ideal radius 7 | Noisy radius 7 | Ideal radius 13 | Noisy radius 13 |
|---:|---:|---:|---:|---:|
| 0.25 | 34.18 Hz | 46.55 Hz | 9.43 Hz | 9.43 Hz |
| 0.50 | 44.08 Hz | 56.45 Hz | 14.38 Hz | 14.38 Hz |
| 1.00 | 63.88 Hz | 76.25 Hz | 21.80 Hz | 24.28 Hz |
| 1.50 | 83.68 Hz | 98.53 Hz | 31.70 Hz | 34.18 Hz |
| 2.00 | 101.00 Hz | 120.80 Hz | 39.13 Hz | 44.08 Hz |

At the grid point nearest 50 Hz, radius-7 relative IOU changes from negative at
slow ideal motion (`q=0.25`: -0.105) to positive at faster motion (`q=1`: +0.051;
`q=2`: +0.067). Noisy radius 7 is more tolerant (`q=0.5`: +0.061; `q=1`:
+0.094). Radius 13 remains strongly detrimental near 50 Hz—for example, ideal
effects range from -0.644 at `q=0.25` to -0.134 at `q=2`.

Final full-resolution outputs are:

- Remote: `results/moving_heatmaps_full/` on `lift4`.
- Local backup: `/home/pc/Downloads/networked_DRG/moving_heatmaps_full_lift4/`.
- Combined figure: `relative_iou_heatmaps_full_all.svg`.
- Radius-specific figures: `relative_iou_heatmaps_full_ce7.svg` and
  `relative_iou_heatmaps_full_ce13.svg` (separate color scales improve contrast).
- Numerical products: `relative_iou_heatmap_full.csv` and `.npz`.

Paper-styled redraws are under `paper_style/` in the same result directories.
They reproduce the plotting conventions in `graphs_forpaper.ipynb`: Matplotlib's
default viridis colormap, 15×5 single-panel layout, `origin='lower'`, aspect 0.2,
the same tick cadence, 300 dpi white PNG output, and the notebook's bidirectional
frequency smoothing (`double_expest`, alpha 0.5). The original unsmoothed CSV/NPZ
remain the authoritative numerical results. Four separate PNG/SVG figures and a
2×2 overview are generated by `plot_moving_heatmaps_paper.py`.

Because complete-cycle alignment quantizes speed most strongly at very low
frequency, the maximum target-realized q difference is 0.451 at the 2 Hz edge.
Exact realized q is included in the CSV and should be used for detailed analysis
of that column.

### Compute-time comparison

The final 210-run study took 18.59 seconds with 64 workers on `lift4`; its worker
times total approximately 882 seconds. A representative longest run took 7.64
seconds on `lift4` and 7.87 seconds on this PC, so single-process speed is nearly
identical. The server advantage is parallel capacity: 128 logical CPUs and
251 GiB RAM versus this PC's 4 cores/8 threads and 15 GiB RAM. At four effective
workers, the 210-run study is estimated at roughly 3.7 minutes ideally, or about
4–6 minutes allowing for contention and laptop thermal throttling. The 4,590-run
coarse heatmap sweep would require at least about 1.5 wall-hours at four cores,
versus 3.8 minutes on the server. The full heatmap required approximately 705
CPU-hours; even ideal four-core scaling would take about 7.3 days on this PC,
before allowing for thermal throttling.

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

Launch or resume the main study (the final run used 64 workers):

```sh
python moving_experiment.py --mode main --jobs WORKERS --output results/moving_v2
python summarize_moving.py --input results/moving_v2
```

Every run is saved atomically. Repeating a launch skips valid completed run IDs.

Generated outputs belong under `results/moving_v2/` and are excluded from Git.
Final aggregate tables are small enough to preserve separately if desired.

## Scaling note

The sparse engine updates only local CE neighbors and stores cycle/bin summaries
rather than full voltage, agent, current, and spike matrices. Sparse event storage
could be added later for selected diagnostic runs, but is deliberately disabled
for the 210-run study.
