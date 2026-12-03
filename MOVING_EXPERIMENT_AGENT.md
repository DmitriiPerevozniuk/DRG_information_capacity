# Agent handoff: moving-stimulus experiment

## Non-negotiable constraints

1. Do not alter the numerical behavior or public API of `model.py`.
2. Implement moving/large-scale work in separate files.
3. Preserve the 260-neuron absolute stimulus width.
4. Use an explicit intended-stimulus mask; never infer moving ground truth from
   cumulative input amplitude.
5. Disable CE with `g_ce = 0`, not equal coupling at radius zero, because the
   reference equal matrix retains self-feedback.
6. Pair population and stimulus seeds across CE conditions.
7. Avoid partial first/final pulses by aligning movement to complete cycles.
8. Never overwrite an existing result or checkpoint.
9. Keep generated `.npz`, logs, and checkpoints outside Git under
   `results/moving/` and `logs/`.
10. Record failures as explicit run records; do not silently omit them.

## Target implementation

Create a separate Numba-based local-coupling engine. It should:

- Represent equal or Gaussian CE as offsets/weights of length `2R + 1`, not an
  `N × N` matrix.
- Deposit agent only into valid local neighbors with no wrap-around.
- Retain the reference update order: previous-step spike deposition, agent decay,
  refractory/voltage update, then current-step spike recording.
- Generate background and weak-periodic moving input online from a dedicated
  stimulus seed, independent of model activity.
- Generate heterogeneous rest, threshold, and reset values from a separate
  population seed.
- Store only per-cycle and fixed-bin summaries by default.
- Optionally store sparse spike events for small diagnostics.

Suggested files:

```text
moving_model.py             sparse/streaming kernel and one-run API
moving_experiment.py        design generation, parallel execution, checkpoints
summarize_moving.py         paired statistics and compact report generation
test_moving_model.py        validation and symmetry tests
```

## Validation gates

Do not launch the 4,000-neuron study until all gates pass.

### Gate 1: local coupling equivalence

For predetermined current and identical initial state at `N=40–400`, compare the
sparse local kernel to `model.run_lif_kernel` for equal coupling radii 0, 1, 3.5,
7, and 13, plus representative Gaussian radii. Compare spikes exactly and voltage/
agent state within float32 tolerance. Remember that equal radius zero includes
self-feedback; `g_ce=0` is the true disabled condition.

### Gate 2: moving-mask tests

Test both directions, edge margins, static mode, cycle alignment, footprint width,
and pulse completeness. Confirm that mirrored trajectories produce mirrored masks.

### Gate 3: deterministic pairing

With identical population/stimulus seeds, CE-off/radius-7/radius-13 runs must
receive identical external input statistics and initial populations. Rerunning a
configuration must reproduce all summary arrays exactly on the same host.

### Gate 4: small scientific pilot

Run `N=400` and `N=1,000` pilots covering static, `q=1`, both directions, CE off,
radius 7, radius 13, and both input regimes. Inspect IOU, lag, asymmetry, width,
cycle counts, and post-movement bins for impossible values.

### Gate 5: resource benchmark

Benchmark one longest (`q=0.5`) `N=4,000` run on `lift4`. Record elapsed time and
peak RSS. Choose process count so predicted aggregate RAM and CPUs remain below
90% of the host's available resources. Prefer a conservative initial batch even
though authorization permits up to 90%.

## Main study design

See `MOVING_EXPERIMENT.md`. Expected total is 210 runs:

- N = 4,000, width = 260, margins = 500.
- q = 0, 0.5, 1, 2.
- Ideal and noisy regimes.
- CE off, equal radius 7, equal radius 13.
- Both directions for moving runs.
- Five paired seeds.
- 220 ms pre-period and 440 ms post-period.

## Checkpointing and recovery

Generate a deterministic run ID from the scientific parameters and seeds. Each
worker writes one temporary result and atomically renames it after successful
completion. The launcher must skip valid completed run IDs and rerun missing or
invalid ones. Maintain a manifest containing expected, complete, failed, and
pending counts.

Recommended structure:

```text
results/moving/
  manifest.json
  runs/
    <run-id>.npz
  aggregate.npz
  summary.json
logs/
  moving-launch.log
```

Do not rely solely on a parent process's in-memory result list. An interrupted SSH
session or worker pool must not discard completed simulations.

## Remote host state

The repository is deployed on `lift4` at:

```text
/home/DmitriiPerevozniuk/DRG_information_capacity
```

Validated environment:

- Ubuntu 24.04
- Python 3.12.3
- NumPy 2.4.6
- Numba 0.65.1
- llvmlite 0.47.0
- 128 logical CPUs
- approximately 251 GiB total RAM
- `uv` available at `/usr/local/bin/uv`

Activate with:

```sh
cd ~/DRG_information_capacity
source .venv/bin/activate
```

The paper-scale reference run produced 21,519 spikes in 1.29 seconds with peak
RSS approximately 556 MiB, matching the local result exactly.

## Launch safety

- Use `tmux`, `systemd-run --user`, or `nohup` with redirected logs so SSH loss
  does not terminate the study.
- Verify whether `lift4` is shared and follow local scheduling policy. Do not run
  large pools on a login node if a scheduler is required.
- Start with the benchmark and pilot; do not immediately allocate 115 processes.
- Record the chosen worker count and host load in the manifest.

## Analysis requirements

Use paired CE-minus-off differences per seed. Report mean, SD, median, and a
bootstrap confidence interval where appropriate. Normalize lag direction so
positive always means trailing. Compare left/right mirrored conditions as a bias
check. Do not interpret pooled cycles as independent biological replicates;
seeds/runs are the replicate level.

## Current recovery point

Implementation now exists in `moving_model.py`, `moving_experiment.py`, and
`summarize_moving.py`, with tests in `test_moving_model.py`.

Completed locally:

- Gate 1: exact spike, voltage-history, and agent-history equality against the
  dense reference kernel for equal radii 0, 1, 3.5, 7, and 13 and Gaussian radii
  0, 3.5, and 7 under predetermined input.
- Gate 2: mirrored trajectory, complete-cycle, static, bounds, and invalid-
  direction tests pass.
- Gate 3: deterministic reruns are exact and paired CE conditions report equal
  background/recruitment event counts.
- Gate 4 local pilot: all 36 N=400/N=1,000 runs completed; checkpoint resume and
  summarization were tested; IOU and other metrics were finite/in range.
- Existing 10 reference tests plus 8 moving tests pass (18 total).

Completed remotely on `lift4`:

- All 18 tests pass under the locked Python 3.12 environment after the margin and
  run-identity correction.
- Gate 4 remote pilot: all 36 runs completed in 2.1 seconds with 8 workers;
  relaunch skipped all 36 valid checkpoints; summarization produced 24 pairs.
- Gate 5 benchmark: the longest N=4,000 noisy q=0.5 radius-13 run completed
  successfully in 8.27 seconds. `/usr/bin/time -v` reported 126,992 KiB maximum
  RSS for the parent/worker benchmark invocation and no swaps.
- A 64-worker main launch is selected. Even a conservative 130 MiB per worker
  projects to roughly 8.2 GiB, far below available server RAM, while using 50%
  of 128 logical CPUs (below the authorized 90% ceiling).

The first 210-run launch completed without failures, but pre-interpretation
inspection found that `base_config` used a 400-neuron margin at N=4,000 because
the pilot scaling expression was also applied to the main design. The documented
design requires 500. Those outputs are preserved as a preliminary set and must
not be reported as the final experiment.

The launcher is corrected to use margin 500 at N>=4,000. Run IDs now include
width, margin, and a SHA-256 digest of the complete scientific specification, so
changed configurations cannot reuse stale checkpoints. The summarizer now also
records post-movement spikes, final agent concentration, and the final/initial
post-period agent ratio to detect self-sustaining CE activity.

The corrected study is complete:

- Corrected benchmark: 7.64 seconds and approximately 128 MiB peak RSS.
- Main launch: 64 workers, 210/210 complete, 0 failed, 0 pending, 18.59 seconds.
- Summary: 210 run records and 140 paired CE-minus-off comparisons.
- Remote final results:
  `/home/DmitriiPerevozniuk/DRG_information_capacity/results/moving_v2`.
- Local recovery copy:
  `/home/pc/Downloads/networked_DRG/moving_results_lift4_v2`.
- Preliminary margin-400 results remain in remote `results/moving` and local
  `moving_results_lift4`; do not report them as final and do not delete them.

Final scientific conclusions:

- Radius 7 improves static IOU by +0.1140 ideal and +0.2738 noisy. For moving
  input it changes IOU by -0.0219/+0.0553 at q=0.5, +0.0483/+0.0919 at q=1,
  and +0.0689/+0.0698 at q=2 (ideal/noisy).
- Radius 7 adds a decaying trailing lag: approximately 30.5/46.8 neurons at
  q=0.5, 11.7/18.1 at q=1, and 3.3/4.2 at q=2 (ideal/noisy).
- Radius 13 degrades moving IOU in every condition: approximately -0.62/-0.45 at
  q=0.5, -0.59/-0.43 at q=1, and -0.15/-0.10 at q=2.
- Radius 13 produces enormous trailing lag (about 773–786 neurons at q=0.5 and
  q=1) and self-sustaining post-movement activity. At q=0.5 there are roughly
  273k–276k post spikes, final agent is 3.68–3.72 million, and the post-agent
  ratio exceeds one. A fitted decay constant is invalid in that regime.
- Detection fraction is 1.0 throughout. The effect is localization, not event
  detection. Mirrored directions are broadly symmetric; unstable radius-13 q=2
  has the greatest direction/seed variability.

No simulation work remains. The next recovery action is only to verify and push
the final documentation commit. Preserve both result directories and their
manifests.

## Speed-frequency heatmap follow-up

`moving_heatmaps.py` adds a separate checkpointed 9-speed × 9-frequency sweep.
It uses the paper convention `relative IOU = CE IOU - CE-off IOU`, with ideal and
noisy panels for radii 7 and 13. Design: N=4,000, width=260, margin=500, five
seeds, and both directions for moving cases.

Completed on `lift4` with 96 workers:

- 4,590/4,590 runs complete; 0 failed; 0 pending.
- Wall time: 229 seconds; summed worker time: 21,766.5 seconds.
- Remote directory:
  `/home/DmitriiPerevozniuk/DRG_information_capacity/results/moving_heatmaps`.
- Local recovery copy:
  `/home/pc/Downloads/networked_DRG/moving_heatmaps_lift4` (approximately 110 MB).
- Main figure: `relative_iou_heatmaps.svg`; numerical products are CSV and NPZ.

The qualitative result is a speed-frequency stability boundary. Radius 7 is
beneficial at low/moderate frequency but becomes detrimental at high frequency,
especially for slow motion. Radius 13 is strongly detrimental for nearly all
moving conditions above the lowest-frequency edge. Static CE generally benefits
from increasing frequency. Target q is plotted; exact cycle-aligned realized q
is retained in each run and in the aggregate CSV. The largest absolute deviation
from target is 0.318 at the 2 Hz edge and should be considered when interpreting
that column.

### Full-resolution replacement

The 9×9 map above is a coarse preview, not the final paper-resolution figure.
`moving_heatmaps_full.py` defines the replacement:

- 81 frequencies from 2–200 Hz, matching the paper's frequency resolution.
- 120 moving speeds from q=0.25–2.0. Static q=0 is excluded from this continuous
  moving-speed axis and remains available in the main study.
- Ideal/noisy regimes, CE off/radius 7/radius 13, five seeds, both directions.
- 19,440 atomic cell checkpoints (81 × 120 × 2 regimes), each containing 30
  simulations; 583,200 full N=4,000 simulations total.
- Compact cell checkpoints avoid hundreds of thousands of individual run files.

Recovery command (80 workers is the thermally validated maximum used here):

```sh
python moving_heatmaps_full.py --jobs 80 \
  --output results/moving_heatmaps_full
```

The launcher resumes valid cell files and writes full CSV/NPZ matrices plus
combined, radius-7, and radius-13 SVG heatmaps. Implementation and 20 tests pass
locally and remotely. One 30-simulation remote cell validated in 56.6 seconds
before the full launch.

Thermal adjustment: the 112-worker run drove the hotter EPYC 7763 socket to
95.4 C. It was stopped after 3,590 valid cells and resumed from those checkpoints
with 80 workers. At steady reduced load, socket Tctl readings were 78.6 C and
91.4 C. The active log is `logs/moving-heatmaps-full.log`; the preserved first
phase log is `logs/moving-heatmaps-full-112.log`. Continue monitoring the hotter
socket and reduce further if it returns to approximately 95 C.

Final full-resolution state:

- 19,440/19,440 cells complete; 0 failed; 0 pending.
- 583,200 full simulations and 38,880 aggregate CE comparison rows.
- First phase: 3,590 cells at 112 workers in approximately 3,634 seconds.
- Second phase: 15,850 cells at 80 workers in 26,905.6 seconds.
- Total active wall time: approximately 30,540 seconds (8 h 29 min).
- Recorded second-phase worker time: 2,140,854.9 seconds (594.7 CPU-hours).
  Estimated total including phase one: approximately 705 CPU-hours.
- Four 120×81 matrices are finite and complete; each cell has ten paired runs.
- Remote results: `/home/DmitriiPerevozniuk/DRG_information_capacity/results/moving_heatmaps_full`.
- Local backup: `/home/pc/Downloads/networked_DRG/moving_heatmaps_full_lift4`
  (approximately 92 MB).
- Final figures: `relative_iou_heatmaps_full_all.svg`,
  `relative_iou_heatmaps_full_ce7.svg`, and
  `relative_iou_heatmaps_full_ce13.svg`.
- Paper-styled redraws are in the `paper_style/` subdirectory as four separate
  PNG/SVG panels and one combined PNG/SVG overview. They use the exact notebook
  smoothing direction and alpha, viridis, figure geometry, tick cadence, labels,
  and 300 dpi PNG export. `plot_moving_heatmaps_paper.py` is the reproducible
  renderer; `requirements-plot.txt` provides its optional Matplotlib dependency.

The dense result confirms the coarse-map conclusion. The highest sampled
positive-effect frequency rises with speed. For radius 7 it ranges from
34.18→101 Hz (ideal) and 46.55→120.8 Hz (noisy) between q=0.25 and q=2. Radius
13 has a much smaller positive region: 9.43→39.13 Hz ideal and 9.43→44.08 Hz
noisy. The maximum target-realized q difference is 0.451 at 2 Hz because complete
cycle alignment is coarse there.
