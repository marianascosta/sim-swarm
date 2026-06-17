#!/usr/bin/env bash
set -euo pipefail
# ──────────────────────────────────────────────────────────────────────
# benchmark.sh — run the full pysimbay benchmark suite + all plots
#
# Usage:
#   ./benchmark.sh                    # run everything (auto-detects GPU/Ray)
#   ./benchmark.sh --quick            # skip distributed + resource sweeps
#   ./benchmark.sh --plots-only       # regenerate plots from existing results
#   ./benchmark.sh --help
#
# Output:
#   benchmarks/results/<ts>_full-suite/
#     suite-summary.txt               # one-liner per sweep
#     └─ <sweep-name>/                # standard sweep dirs, each with plots
# ──────────────────────────────────────────────────────────────────────

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV_PYTHON="$SCRIPT_DIR/.venv/bin/python"
RESULTS="$SCRIPT_DIR/benchmarks/results"
BENCH="$VENV_PYTHON $SCRIPT_DIR/benchmarks/bench.py"
PLOTS="$VENV_PYTHON $SCRIPT_DIR/benchmarks/plots.py"

# ── helpers ────────────────────────────────────────────────────────────
red()    { printf '\033[31m%s\033[0m\n' "$*"; }
green()  { printf '\033[32m%s\033[0m\n' "$*"; }
yellow() { printf '\033[33m%s\033[0m\n' "$*"; }
bold()   { printf '\033[1m%s\033[0m\n' "$*"; }
info()   { printf '  ▸ %s\n' "$*"; }
die()    { red "$*"; exit 1; }

has_gpu() {
  "$VENV_PYTHON" -c "import warp as wp; wp.init(); raise SystemExit(0 if wp.is_cuda_available() else 1)" >/dev/null 2>&1 && return 0
  command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1
}
has_ray()    { "$VENV_PYTHON" -c "import ray; ray.init(ignore_reinit_error=True, address='ray://127.0.0.1:10001'); ray.shutdown()" 2>/dev/null; }
has_cmd()    { command -v "$1" &>/dev/null; }
ts()         { date +%Y%m%d_%H%M%S; }

# ── options ────────────────────────────────────────────────────────────
QUICK=false
PLOTS_ONLY=false

while [[ $# -gt 0 ]]; do
  case "$1" in
    --quick)      QUICK=true; shift ;;
    --plots-only) PLOTS_ONLY=true; shift ;;
    --help)       sed -n '2,12p' "$0"; exit 0 ;;
    *)            die "Unknown option: $1" ;;
  esac
done

# ── detect capabilities ──────────────────────────────────────────────
GPU_AVAIL=false
RAY_AVAIL=false

if has_cmd python3; then
  if has_gpu; then
    GPU_AVAIL=true
  fi

  if has_ray; then
    RAY_AVAIL=true
    green "  ✓ Ray cluster reachable at ray://127.0.0.1:10001"
  else
    yellow "  ✗ No Ray cluster — distributed sweeps will be skipped"
  fi
fi

# Also check for a display-less matplotlib backend.
export MPLBACKEND=${MPLBACKEND:-Agg}

# ── run or skip ───────────────────────────────────────────────────────
SUITE_DIR="$RESULTS/$(ts)_full-suite"
mkdir -p "$SUITE_DIR"

SUMMARY="$SUITE_DIR/suite-summary.txt"
exec > >(tee -a "$SUMMARY") 2>&1

bold ""
bold "╔══════════════════════════════════════════════════════════════╗"
bold "║  pysimbay Full Benchmark Suite                              ║"
bold "║  $(date)                         ║"
bold "╚══════════════════════════════════════════════════════════════╝"
bold ""

run_sweep() {
  local name="$1"; shift
  info "Running: $name"
  $BENCH "$name" "$@" 2>&1 | sed 's/^/       /'
  info "Done:    $name"
  echo ""
}

# ──────────────────────────────────────────────────────────────────────
# SECTION 1 — Sweep benchmarks (canonical comparison experiments)
# ──────────────────────────────────────────────────────────────────────

if $PLOTS_ONLY; then
  info "Plots-only mode: skipping sweeps"
  echo ""
else
  # 1a — Warp vs MuJoCo CPU (GPU required)
  if $GPU_AVAIL; then
    run_sweep warp-vs-cpu
  else
    yellow "  SKIP: warp-vs-cpu (needs GPU)"
  fi

  # 1b — Warp particle scaling (GPU required)
  if $GPU_AVAIL; then
    run_sweep warp-particles
  else
    yellow "  SKIP: warp-particles (needs GPU)"
  fi

  # 1c — Worker scaling (local, MuJoCo CPU)
  run_sweep workers

  # 1d — MuJoCo backends (GPU + Ray required)
  if $GPU_AVAIL && $RAY_AVAIL; then
    if $QUICK; then
      info "Skipping mujoco-backends (--quick)"
    else
      run_sweep mujoco-backends
    fi
  else
    yellow "  SKIP: mujoco-backends (needs GPU + Ray)"
  fi

  # 1e — Distributed warp nodes (GPU + Ray required)
  if $GPU_AVAIL && $RAY_AVAIL; then
    if $QUICK; then
      info "Skipping warp-nodes (--quick)"
    else
      run_sweep warp-nodes
    fi
  else
    yellow "  SKIP: warp-nodes (needs GPU + Ray)"
  fi

  # 1f — Workers resource usage (GPU + Ray required)
  if $GPU_AVAIL && $RAY_AVAIL; then
    if $QUICK; then
      info "Skipping workers-resources (--quick)"
    else
      run_sweep workers-resources
    fi
  else
    yellow "  SKIP: workers-resources (needs GPU + Ray)"
  fi
fi

# ──────────────────────────────────────────────────────────────────────
# SECTION 2 — Generate all plots for every completed sweep
# ──────────────────────────────────────────────────────────────────────

bold "── Generating plots ──"
echo ""

find_sweep() {
  local pattern="$1"
  # Pick the most recent sweep directory matching the pattern.
  ls -dt "$RESULTS"/*"$pattern"* 2>/dev/null | head -1 || true
}

render_plots() {
  local sweep_dir="$1"; shift
  local sweep_name="$1"; shift
  local plots_to_render=("$@")

  if [[ -z "$sweep_dir" || ! -d "$sweep_dir" ]]; then
    yellow "  SKIP: no sweep dir found for '$sweep_name'"
    return
  fi

  local rel="${sweep_dir#$RESULTS/}"
  info "Plots for $rel"

  for plot_name in "${plots_to_render[@]}"; do
    if $PLOTS "$plot_name" "$sweep_dir" 2>/dev/null; then
      green "    ✓ $plot_name"
    else
      yellow "    ✗ $plot_name (skipped)"
    fi
  done
  echo ""
}

# Find the latest sweep for each kind.
WARP_VS_CPU=$(find_sweep "warp-vs-cpu")
WARP_PARTICLES=$(find_sweep "warp-particles")
WARP_WORKERS=$(find_sweep "warp-workers")
WARP_NODES=$(find_sweep "warp-nodes")
MUJOCO_BACKENDS=$(find_sweep "mujoco-backends")
WORKERS_RESOURCES=$(find_sweep "workers-resources")
WORKERS_SWEEP=$(find_sweep "workers")

# Basic throughput plots
render_plots "$WARP_VS_CPU"     "warp-vs-cpu"      "warp-vs-cpu"
render_plots "$WARP_PARTICLES"  "warp-particles"    "particles" "world-particles" "throughput-model" "steptime-fit"
render_plots "$WARP_NODES"      "warp-nodes"        "nodes" "speedup"
render_plots "$MUJOCO_BACKENDS" "mujoco-backends" \
  "mujoco-backends" "mujoco-backend-summary" \
  "mujoco-backend-speedup" "mujoco-backend-resources"
render_plots "$WORKERS_RESOURCES" "workers-resources" "resources"
render_plots "$WORKERS_SWEEP"   "workers"           "workers"

# Per-run analysis plots from the warp-particles sweep (pick first run).
if [[ -n "$WARP_PARTICLES" ]]; then
  FIRST_RUN=$(ls -d "$WARP_PARTICLES"/*_warp_p*_w1 2>/dev/null | head -1 || true)
  if [[ -n "$FIRST_RUN" ]]; then
    info "Per-run analysis plots from $FIRST_RUN"
    render_plots "$FIRST_RUN" "resample-throughput" "resample-throughput"
    render_plots "$FIRST_RUN" "estimation"          "estimation"
    render_plots "$FIRST_RUN" "latency-spans"       "latency-spans"
  fi
fi

# ──────────────────────────────────────────────────────────────────────
# SECTION 3 — Summary table
# ──────────────────────────────────────────────────────────────────────

bold ""
bold "╔══════════════════════════════════════════════════════════════╗"
bold "║  Suite Summary                                              ║"
bold "╚══════════════════════════════════════════════════════════════╝"
echo ""

declare -A LABELS
LABELS[warp-vs-cpu]="GPU vs CPU throughput (particles sweep)"
LABELS[warp-particles]="Single-GPU particle scaling"
LABELS[warp-nodes]="Distributed node scaling"
LABELS[workers]="Worker scaling (local CPU)"
LABELS[mujoco-backends]="MuJoCo backend comparison"
LABELS[workers-resources]="Resource usage vs workers"

for key in warp-vs-cpu warp-particles warp-nodes workers mujoco-backends workers-resources; do
  dir_var="${key//-/_}"
  dir_var="${dir_var^^}"
  dir_path=$(find_sweep "$key")
  if [[ -n "$dir_path" ]]; then
    ok=$(grep -c '"status": "ok"' "$dir_path/summary.jsonl" 2>/dev/null || true)
    err=$(grep -c '"status": "error"' "$dir_path/summary.jsonl" 2>/dev/null || true)
    total=$(( ok + err ))
    if [[ "$total" -gt 0 ]]; then
      printf "  %-25s %s — %d runs (%d ok, %d err)\n" \
        "${LABELS[$key]:-$key}" "$(basename "$dir_path")" "$total" "$ok" "$err"
    else
      printf "  %-25s %s — (empty)\n" "${LABELS[$key]:-$key}" "$(basename "$dir_path")"
    fi
  else
    printf "  %-25s (not run)\n" "${LABELS[$key]:-$key}"
  fi
done

echo ""
bold "Results: $SUITE_DIR"
echo ""
green "Done."
