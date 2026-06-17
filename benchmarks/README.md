# benchmarks

A simpler benchmark harness for pysimbay. One Python file, config-as-data, and
**every run always persists both the values it used and the results it produced**.

## Why this exists

The `demo/` benchmarks drive everything through ~25 environment variables spread
across two bash scripts and a 400-line Python file. The "values used for each run"
have to be reconstructed (a `requested` vs `resolved` block) and end up duplicated
in two places. Persistence is a side effect of generating plots.

This harness inverts that:

- **Config is data.** Every knob lives on one frozen `BenchConfig` dataclass.
  No env-var layering — the config you pass in *is* the record of what ran.
- **Always persists.** `config.json` is written **before** the run starts (so the
  exact values survive even a crash); `result.json` is written after. A sweep
  appends to `summary.jsonl` after every point, so a crash mid-sweep keeps all
  completed runs.
- **One run = one directory.** No shared timestamps threaded through env vars.

## Usage

```bash
# full benchmark suite + every supported plot
make -f makefile.bench bench

# regenerate every supported plot from latest results without rerunning benchmarks
make -f makefile.bench plots-only

# single run
python benchmarks/bench.py single --particles 1000 --steps 100

# particle-count sweep (fixed workers) — find where the GPU saturates
python benchmarks/bench.py particles --particles 600 1000 1400 1800 --workers 1

# worker-count sweep (fixed particles) — scaling
python benchmarks/bench.py workers --workers 1 2 4 --particles 1200

# distributed / GPU (needs the Ray client reachable on :10001)
python benchmarks/bench.py particles --execution distributed --physics warp \
    --device cuda --gpus-per-worker 0.1
```

Run `python benchmarks/bench.py --help` for all flags.

### Canonical comparison experiments

Named experiments produce throughput comparison plots. Each fixes its
physics/execution knobs (so it is reproducible) and auto-draws its plot from the
persisted summary when it finishes. `--particles` / `--workers` override only the
swept axis.

```bash
# (1) Warp vs MuJoCo CPU — steps/s vs particles, 2 curves (one per physics), local
python benchmarks/bench.py warp-vs-cpu      # particles 100,500,1000,1500,2000

# (2) Warp local — steps/s vs particles, 1 curve
python benchmarks/bench.py warp-particles   # particles 1000,1200,1400,1600,1800,2200,2400,2600,3000

# (3) Warp distributed — steps/s vs nodes, 1 curve, 500 particles, 0.25 GPU/worker
python benchmarks/bench.py warp-nodes       # nodes 1,2,3  (needs Ray on :10001)

# (4) MuJoCo vs MuJoCo-Warp vs MuJoCo-Warp + Ray.io (PySimbay), 3 actors
python benchmarks/bench.py mujoco-backends  # particles 200,400,600,800,1000

# (5) Physical resource usage (RAM/VRAM/CPU-time/GPU-mem, absolute) vs workers,
#     constant 200 particles, warp distributed
python benchmarks/bench.py workers-resources   # workers 2,4,6,8
```

`warp-*` need a CUDA GPU; `warp-nodes` and `workers-resources` also need the Ray client reachable.
Distributed runs read the scene from the worker image at `/serve_app/scene/scene.xml`
(not this repo). Override with `--model <path>` if your image differs.

## Output layout

```
benchmarks/results/<timestamp>_<sweep>/
├── sweep.json          # the whole sweep request: every config in the sweep
├── summary.jsonl       # one row per run (appended incrementally)
├── summary.csv         # the same rows, tidy columns for spreadsheets
├── 00_p600_w1/
│   ├── config.json     # exact values used for this run (written before it runs)
│   └── result.json     # estimate, error, timing, throughput, resources, metrics
├── 01_p1000_w1/
│   └── ...
```

`results/` is git-ignored (only `.gitkeep` is tracked).

## How the metrics are read (and their caveats)

These come from `pysimbay`'s `ResourceTracker` / step metrics. Read them right:

- **Throughput** — `throughput_steps_per_s` uses the **median of the steady-state
  steps** (step 0 is dropped: it pays JIT/compile + allocation and is usually the
  slowest). `warmup_step_ms` records what was excluded. `world_steps_per_s` =
  steps/s × particles. `mean_inference_loop_wall_time_ms` is kept for the plotter
  but includes the warmup step, so it is the *pessimistic* number.
- **CPU work** — `total_cpu_time_seconds` (process `rusage`, summed over
  controller + workers) is the accurate measure of compute. Prefer it over
  `peak_cpu_utilization_pct`, which is sampled from `/proc/stat` over a 50 ms
  window and is **host-wide and noisy**.
- **RAM** — `peak_cpu_memory_bytes` is **host-wide** (`/proc/meminfo`
  `MemTotal-MemAvailable`), i.e. the whole node, *not* this run's process. Use
  `cpu_memory_usage_pct` (peak / limit) for a node-relative figure.
- **GPU memory** — `peak_gpu_memory_bytes` is a real high-water mark (warp mempool
  or NVML). Requires per-step sampling, which is **on by default** here
  (`resource_sampling=True`); without it the tracker skips the GPU read and the
  value is 0. Sampling forces a GPU sync each step, so it slightly inflates step
  time — that is why throughput is reported separately.
- **GPU utilization** — `peak_gpu_utilization_pct` is only non-zero when `pynvml`
  or `nvidia-smi` is available. The warp/torch fallback reports `0.0` even under
  full load, so treat 0 as "unknown", not "idle".

## Plotting

The comparison experiments above plot themselves. To (re)draw any plot from a
persisted sweep:

```bash
python benchmarks/plots.py warp-vs-cpu benchmarks/results/<sweep>   # 2 curves by physics
python benchmarks/plots.py particles   benchmarks/results/<sweep>   # filter steps/s vs particles
python benchmarks/plots.py world-particles benchmarks/results/<sweep> # world steps/s vs particles
python benchmarks/plots.py workers     benchmarks/results/<sweep>   # 1 curve vs workers
python benchmarks/plots.py nodes       benchmarks/results/<sweep>   # 1 curve vs nodes (same data, relabelled)
python benchmarks/plots.py mujoco-backends benchmarks/results/<sweep> # control-loop throughput
python benchmarks/plots.py mujoco-backend-summary benchmarks/results/<sweep>   # throughput/latency/accuracy
python benchmarks/plots.py mujoco-backend-speedup benchmarks/results/<sweep>   # speedup over MuJoCo
python benchmarks/plots.py mujoco-backend-resources benchmarks/results/<sweep> # CPU/RAM/VRAM/GPU activity
python benchmarks/plots.py resources   benchmarks/results/<sweep>   # RAM/VRAM/CPU/GPU-mem (absolute) + resources.csv
```

Scaling-model figures (fit the per-step cost law `step_ms = a + b·N` from a
particle sweep; see `SCALABILITY.md` for the analysis):

```bash
# Single-GPU throughput with fitted model, hardware asymptote, and saturation knee
python benchmarks/plots.py throughput-model benchmarks/results/<warp-particles-sweep>

# Per-step latency vs particles — visualises the fixed (sync) vs marginal (compute) split
python benchmarks/plots.py steptime-fit     benchmarks/results/<warp-particles-sweep>

# Speedup + parallel efficiency vs nodes, against the ideal linear line
python benchmarks/plots.py speedup          benchmarks/results/<warp-nodes-sweep>
```

`warp-particles` auto-emits `particles`, `world-particles`, `throughput-model`,
and `steptime-fit`; `warp-nodes` auto-emits `speedup`.

`mujoco-backends` auto-emits:

- `throughput_mujoco_backends.png` — filter steps/s vs particles.
- `mujoco_backend_summary.png` — steps/s, world-steps/s, latency, and final error.
- `mujoco_backend_speedup.png` — MuJoCo-Warp and Ray.io/PySimbay speedup over
  matched-particle MuJoCo runs.
- `mujoco_backend_resources.png` — CPU work, host RAM, VRAM, and GPU utilisation
  cost for each backend.

`summary.jsonl` is also schema-compatible with the older demo plotter, so its
resource/throughput charts come for free:

```bash
python demo/benchmark_plots.py benchmarks/results/<timestamp>_<sweep>/summary.jsonl
```

### Per-run analysis plots

These read a single run's `result.json` (pass a run directory or the file):

```bash
RUN=benchmarks/results/<sweep>/00_warp_p2000_w1

# Resampling vs throughput — per-step scatter, coloured by resample, with Pearson r
python benchmarks/plots.py resample-throughput "$RUN"

# Filter math — estimate convergence (±1 std band vs true) and relative error per step
python benchmarks/plots.py estimation "$RUN"

# End-to-end pipeline latency — sequential spans of one filter step (a trace view):
#   State sync -> Physics rollout -> Likelihood eval -> Weight update -> Resampling
#   -> Filter overhead -> Orchestration, averaged over the steady-state steps.
python benchmarks/plots.py latency-spans "$RUN"
```

Caveat for `latency-spans`: per-step resource sampling adds a ~50 ms CPU-utilisation
read that is attributed to **Orchestration**. For a clean latency trace, generate
the run with sampling off:

```bash
python benchmarks/bench.py single --particles 2000 --physics warp --device cuda --no-sampling
python benchmarks/plots.py latency-spans benchmarks/results/<sweep>/00_warp_p2000_w1
```

## Adding a new sweep

Build a list of `BenchConfig` and call `run_sweep(name, configs)`. For example,
a resample-ratio sweep is just:

```python
from benchmarks.bench import BenchConfig, run_sweep
from dataclasses import replace

base = BenchConfig(num_particles=1000)
run_sweep("ess", [replace(base, resample_ess_ratio=r) for r in (0.25, 0.5, 0.75)])
```

## Publication-readiness gaps

The current plots are enough for an engineering benchmark report, but a scientific
benchmark section still needs:

- Repeated runs (`n >= 3`) with error bars or confidence intervals on every
  headline throughput/speedup plot.
- Weak scaling: fixed particles per Ray actor while actors/nodes increase.
- Strong scaling at large particle counts (for example >=10k particles), not only
  the current small fixed-500-particle distributed sweep.
- True multi-node Ray placement across machines, with hardware/network
  provenance captured per run.
- Backend latency breakdowns for distributed runs: serialization, Ray RPC,
  scatter/gather, state sync, physics, likelihood, and resampling.
- Accuracy-vs-cost curves: error or posterior uncertainty vs particles, runtime,
  and resource cost.
- Resource efficiency plots: world-steps/s per CPU-second, per GiB VRAM, and per
  watt if power telemetry is available.
