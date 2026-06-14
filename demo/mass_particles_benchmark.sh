#!/usr/bin/env bash
#
# Particle-count sweep benchmark: fixed workers, increasing NUM_PARTICLES.
# Use this to find where the GPU saturates (VRAM / utilisation cliff).
#
# Override via env, e.g.:
#   WORKERS=1 PARTICLES="500 1000 2000 4000 8000" GPU_PER_WORKER=0.10 ./demo/mass_particles_benchmark.sh
#
set -euo pipefail
cd "$(dirname "$0")/.."

NUM_WORKERS="${NUM_WORKERS:-1}"
PARTICLES="${PARTICLES:-600 800 1000 1200 1400 1600 1800}"
GPU_PER_WORKER="${GPU_PER_WORKER:-0.10}"
NUM_FILTER_STEPS="${NUM_FILTER_STEPS:-100}"
MASS_SENSOR="${MASS_SENSOR:-mass_from_force}"
MASS_SIGMA="${MASS_SIGMA:-0.03}"
NOISE_STD="${NOISE_STD:-0.02}"
RESAMPLE_ESS_RATIO="${RESAMPLE_ESS_RATIO:-0.5}"
PHYSICS="${PHYSICS:-warp}"
DEVICE="${DEVICE:-cuda}"
EXECUTION="${EXECUTION:-local}"
BENCHMARK_TIMESTAMP="${BENCHMARK_TIMESTAMP:-$(date +%Y%m%d_%H%M%S)}"
BENCHMARK_DIR="${BENCHMARK_DIR:-$PWD/demo/out/$BENCHMARK_TIMESTAMP}"
RESOURCE_JSONL="${RESOURCE_JSONL:-$BENCHMARK_DIR/mass_particles_benchmark_resources.jsonl}"
RUN_CONTEXT_JSONL="${RUN_CONTEXT_JSONL:-$BENCHMARK_DIR/run_context.jsonl}"
PYSIMBAY_RESOURCE_SAMPLING="${PYSIMBAY_RESOURCE_SAMPLING:-1}"
if [ "$EXECUTION" = "local" ]; then
  MODEL="${MODEL:-$PWD/demo/scene/scene.xml}"
else
  MODEL="${MODEL:-/serve_app/scene/scene.xml}"
fi
RAY_ADDRESS="${RAY_ADDRESS:-ray://127.0.0.1:10001}"
PY="${PY:-.venv/bin/python}"

for n in $PARTICLES; do
  echo "=============================================================="
  echo "particles benchmark: particles=$n workers=$NUM_WORKERS gpu/worker=$GPU_PER_WORKER exec=$EXECUTION"
  echo "benchmark dir: $BENCHMARK_DIR"
  echo "=============================================================="
  EXECUTION="$EXECUTION" \
  NUM_PARTICLES="$n" \
  NUM_WORKERS="$NUM_WORKERS" \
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
