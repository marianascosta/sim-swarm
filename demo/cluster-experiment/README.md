# Cluster Experiment Demo

Self-contained contact-heavy mass-estimation benchmark for PySimbay.

The demo uses the copied scene assets in this folder, generates a dense
primitive-contact scene at runtime, picks up an object with the Franka model,
then runs a Ray/Warp particle-filter sweep. It assumes an existing Ray cluster
with four available GPUs.

Every normal benchmark run automatically writes all plots. There is no separate
plot command.

## Smoke Check

Validate the scene and pickup plan without starting Ray:

```bash
.venv/bin/python demo/cluster-experiment/main.py --quick --dry-run
```

Run a small benchmark that still writes the full plot set:

```bash
.venv/bin/python demo/cluster-experiment/main.py \
  --ray-address ray://127.0.0.1:10001 \
  --quick
```

Run a local Warp smoke test without Ray:

```bash
.venv/bin/python demo/cluster-experiment/main.py \
  --execution local \
  --device cuda \
  --actors 1 \
  --particles-per-gpu 500 \
  --steps 4 \
  --substeps 1 \
  --clutter-bodies 12 \
  --skip-stress
```

## Full Four-GPU Run

```bash
.venv/bin/python demo/cluster-experiment/main.py \
  --ray-address ray://127.0.0.1:10001
```

Default sweep:

- `weak-1gpu`: 5,000 particles on 1 GPU actor.
- `weak-2gpu`: 10,000 particles on 2 GPU actors.
- `weak-4gpu`: 20,000 particles on 4 GPU actors.
- `stress-1gpu-p20000`: 20,000 particles on 1 GPU actor.

Useful overrides:

```bash
.venv/bin/python demo/cluster-experiment/main.py \
  --actors 1,2,4 \
  --particles-per-gpu 6000 \
  --stress-particles 24000 \
  --steps 160 \
  --clutter-bodies 128
```

If Ray workers do not see the same local filesystem path, provide the model path
as it exists on the workers:

```bash
.venv/bin/python demo/cluster-experiment/main.py \
  --worker-model /serve_app/demo/cluster-experiment/scene/scene_cluster.xml
```

## Outputs

Runs are written under:

```text
demo/cluster-experiment/results/<timestamp>_cluster_experiment/
```

Each run gets `config.json` and `result.json`. The root folder gets
`summary.jsonl`, `sweep.json`, `plots.json`, and `plots/`.

Automatically generated plots:

- `resources_<run>.png`: CPU, RAM, GPU, and VRAM over elapsed runtime, labelled
  by driver and Ray worker node, with an aggregate line.
- `wall_clock_<run>.png`: driver-observed distributed barrier wall time per
  filter step.
- `steps_per_second_<run>.png`: simulated world steps per second by worker shard
  and total.
- `mass_estimation.png`: mass estimate convergence for every successful run.
- `scaling_summary.png`: end-to-end runtime and cluster throughput summary.

The wall-clock plot is intentionally driver-observed because PySimbay currently
records barrier latency centrally. Per-node wall-clock latency would require
worker-side timing fields in the distributed filter protocol.
