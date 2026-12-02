# Porting to a remote machine over SSH

Git is the recommended transport for code. FTP is unnecessary. The repository
is public, so the remote machine does not need a GitHub token to clone it.

## 1. Connect and install prerequisites

```sh
ssh USER@HOST
```

The remote machine needs Git, Python 3.11–3.13 and enough RAM. It also needs
either the matching `venv` package or the `uv` tool. For Debian/Ubuntu, an
administrator can install the standard prerequisites with:

```sh
sudo apt-get update
sudo apt-get install -y git python3 python3-venv
```

Do not run this command unless you administer the destination machine. On a
managed cluster, use its Python module or Conda installation instead.

## 2. Clone and validate

```sh
git clone https://github.com/DmitriiPerevozniuk/DRG_information_capacity.git
cd DRG_information_capacity
bash setup.sh --locked
```

`--locked` installs the exact validated package versions. Use `bash setup.sh`
for compatible newer patch releases within `requirements.txt`. The setup runs
the unit tests and a dry-run configuration check.

For subsequent code updates:

```sh
git pull --ff-only
```

## 3. Estimate resources before a run

```sh
.venv/bin/python portable_run.py --dry-run --N 400 --T 2000 --dt 0.05
```

Then run and save spikes plus metadata:

```sh
mkdir -p results logs
.venv/bin/python portable_run.py \
  --N 400 --T 2000 --dt 0.05 --seed 0 \
  --save spikes --output results/run_seed0.npz \
  > logs/run_seed0.log 2>&1
```

Use `--save full` only when voltage, agent and input histories are required;
those result files are large. `--save summary` (the default) prints metadata and
saves nothing unless an output path is supplied. Note that `--save spikes`
reduces the saved file, but the unmodified reference model still allocates all
histories while running; it does not reduce peak simulation RAM.

For a long interactive SSH run, use `tmux` so it survives disconnection:

```sh
tmux new -s drg
# Run the command, then detach with Ctrl-b followed by d.
# Later reconnect and run:
tmux attach -t drg
```

If the machine uses Slurm or another scheduler, submit the same Python command
through the scheduler instead of running it on a login node.

## 4. Retrieve result files

Run this on the source/local machine, not inside the remote shell:

```sh
rsync -avP USER@HOST:/REMOTE/PATH/DRG_information_capacity/results/ ./results/
```

Use `rsync` rather than Git for generated `.npz` results. Result arrays are
intentionally ignored by `.gitignore`.

To copy the working tree without GitHub, use this fallback from the local PC:

```sh
rsync -avP --exclude .git --exclude .venv --exclude __pycache__ \
  /LOCAL/PATH/DRG_information_capacity/ \
  USER@HOST:/REMOTE/PATH/DRG_information_capacity/
```

## Scaling warning

The released model preserves the paper's implementation rather than providing a
large-network engine. For `S = ceil(T/dt)` time steps and `N` neurons, persistent
arrays use approximately:

```text
25 × S × N + 4 × N² bytes
```

before temporary arrays, JIT compilation and Python overhead. Connectivity is a
dense `N × N` matrix. The kernel also loops over every target whenever a source
neuron spikes, even though coupling is local. Increasing only the number of
parameter combinations is straightforward; increasing `N`, duration or temporal
resolution can become expensive quickly.

Run `portable_run.py --dry-run` for each planned scale. For substantially larger
populations, first implement and validate a separate sparse/streaming kernel
against this reference model. Do not silently replace the reference kernel,
because numerical or RNG differences could change results.

## Reproducibility checklist

Record for every remote study:

- Git revision (automatically included by `portable_run.py`).
- Python, NumPy and Numba versions (also included).
- All command-line parameters and random seed.
- CPU architecture and worker count for parameter sweeps.
- Whether results came from the reference or a future optimized kernel.

The same seed is repeatable within the validated environment, but bit-identical
results are not guaranteed across architectures or dependency versions.
