#!/usr/bin/env bash
#
# Mass-estimation benchmark sweep: 1200 particles total, 0.15 GPU per worker,
# 1 -> 4 workers. Runs demo/mass_estimation.py once per worker count on the
# distributed (Ray) backend.
#
# Needs the Ray client reachable (port-forward svc/pysimbay-raycluster-head-svc
# 10001:10001 in another terminal).
#
# Override via env, e.g.:
#   WORKERS="1 2 4" GPU_PER_WORKER=0.15 ./demo/mass_benchmark.sh
#
set -euo pipefail
cd "$(dirname "$0")/.."

NUM_PARTICLES="${NUM_PARTICLES:-1200}"
WORKERS="${WORKERS:-1 2 3 4}"
PARTICLES_PER_ACTOR="${PARTICLES_PER_ACTOR:-}"
GPU_PER_WORKER="${GPU_PER_WORKER:-0.15}"
NUM_FILTER_STEPS="${NUM_FILTER_STEPS:-100}"
MASS_SENSOR="${MASS_SENSOR:-mass_from_force}"
MASS_SIGMA="${MASS_SIGMA:-0.03}"
NOISE_STD="${NOISE_STD:-0.02}"
RESAMPLE_ESS_RATIO="${RESAMPLE_ESS_RATIO:-0.5}"
PHYSICS="${PHYSICS:-warp}"                         # each worker runs a real sim
DEVICE="${DEVICE:-cuda}"
EXECUTION="${EXECUTION:-local}"
BENCHMARK_TIMESTAMP="${BENCHMARK_TIMESTAMP:-$(date +%Y%m%d_%H%M%S)}"
BENCHMARK_DIR="${BENCHMARK_DIR:-$PWD/demo/out/$BENCHMARK_TIMESTAMP}"
RESOURCE_JSONL="${RESOURCE_JSONL:-$BENCHMARK_DIR/mass_benchmark_resources.jsonl}"
RUN_CONTEXT_JSONL="${RUN_CONTEXT_JSONL:-$BENCHMARK_DIR/run_context.jsonl}"
PYSIMBAY_RESOURCE_SAMPLING="${PYSIMBAY_RESOURCE_SAMPLING:-1}"
# Local runs read the model from the repo; distributed workers read it from the
# scene baked into the image.
if [ "$EXECUTION" = "local" ]; then
  MODEL="${MODEL:-$PWD/demo/scene/scene.xml}"
else
  MODEL="${MODEL:-/serve_app/scene/scene.xml}"
fi
RAY_ADDRESS="${RAY_ADDRESS:-ray://127.0.0.1:10001}"
PY="${PY:-.venv/bin/python}"

if [ -n "$PARTICLES_PER_ACTOR" ]; then
  effective_workers=$(( (NUM_PARTICLES + PARTICLES_PER_ACTOR - 1) / PARTICLES_PER_ACTOR ))
  WORKER_RUNS="$effective_workers"
else
  WORKER_RUNS="$WORKERS"
fi

for n in $WORKER_RUNS; do
  echo "=============================================================="
  echo "mass benchmark: workers=$n particles=$NUM_PARTICLES gpu/worker=$GPU_PER_WORKER exec=$EXECUTION"
  if [ -n "$PARTICLES_PER_ACTOR" ]; then
    echo "WORKERS sweep ignored because PARTICLES_PER_ACTOR is set"
    echo "requested WORKERS: $WORKERS"
    echo "effective actors: $n"
    echo "particles/actor: $PARTICLES_PER_ACTOR (override)"
  else
    default_particles_per_actor=$(( NUM_PARTICLES / n ))
    if [ "$default_particles_per_actor" -lt 1 ]; then
      default_particles_per_actor=1
    fi
    echo "particles/actor: $default_particles_per_actor (default)"
  fi
  echo "benchmark timestamp: $BENCHMARK_TIMESTAMP"
  echo "resources jsonl: $RESOURCE_JSONL"
  echo "run context jsonl: $RUN_CONTEXT_JSONL"
  echo "task: sensor=$MASS_SENSOR sigma=$MASS_SIGMA noise_std=$NOISE_STD resample_ess_ratio=$RESAMPLE_ESS_RATIO"
  echo "=============================================================="
  EXECUTION="$EXECUTION" \
  NUM_PARTICLES="$NUM_PARTICLES" \
  NUM_WORKERS="$n" \
  PARTICLES_PER_ACTOR="$PARTICLES_PER_ACTOR" \
  GPU_PER_WORKER="$GPU_PER_WORKER" \
  NUM_FILTER_STEPS="$NUM_FILTER_STEPS" \
  MASS_SENSOR="$MASS_SENSOR" \
  MASS_SIGMA="$MASS_SIGMA" \
  NOISE_STD="$NOISE_STD" \
  RESAMPLE_ESS_RATIO="$RESAMPLE_ESS_RATIO" \
  PHYSICS="$PHYSICS" \
  DEVICE="$DEVICE" \
  MODEL="$MODEL" \
  RAY_ADDRESS="$RAY_ADDRESS" \
  BENCHMARK_TIMESTAMP="$BENCHMARK_TIMESTAMP" \
  BENCHMARK_DIR="$BENCHMARK_DIR" \
  RESOURCE_JSONL="$RESOURCE_JSONL" \
  RUN_CONTEXT_JSONL="$RUN_CONTEXT_JSONL" \
  PYSIMBAY_RESOURCE_SAMPLING="$PYSIMBAY_RESOURCE_SAMPLING" \
    "$PY" demo/mass_estimation.py
  echo
done

echo "=============================================================="
echo "Generating plots from $RESOURCE_JSONL"
echo "=============================================================="
"$PY" demo/benchmark_plots.py "$RESOURCE_JSONL" --output-dir "$BENCHMARK_DIR"
