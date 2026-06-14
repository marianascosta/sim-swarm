# Benchmark analysis — what each use case measures and what the data means

This document explains every benchmark use case in `benchmarks/`: the question it
answers, the configuration it runs, the data it produces, what the numbers
actually mean, and how to read them. Numbers quoted below are from the runs
already in `benchmarks/results/` (dated 2026-06-14) and are illustrative of the
*shapes* to expect, not fixed targets.

## The scenario being measured

Every run is the same task: a **particle filter estimates an object's mass** from
a (synthetic) force sensor. Each particle is a candidate mass; each filter step
advances a physics simulation, scores particles against the observation, updates
weights, and resamples when the effective sample size collapses. So the benchmark
exercises a real inference loop, not a microbenchmark.

Two throughput notions recur:

- **steps/second** — filter iterations per second = `1000 / median steady-state
  step wall-time`. This is the control-loop rate (how fast the estimator runs).
- **world-steps/second** — `steps/s × particles` = physics worlds advanced per
  second. This is the simulation engine's raw throughput.

The distinction matters: a GPU can keep steps/s roughly flat while particles grow,
which means world-steps/s climbs — the engine is doing far more work per step at
no extra wall-clock cost.

The first step of every run is dropped as **warmup** (JIT/compile + allocation);
throughput uses the median of the remaining steps.

---

## 1. `warp-vs-cpu` — does GPU physics beat CPU?

**Question.** For this workload, when is MuJoCo Warp (GPU) faster than MuJoCo
(CPU), and by how much?

**Config.** Local, single worker, physics ∈ {warp, cpu}, particles swept
(100–1000). Two throughput curves, grouped by physics.

**What the data shows** (`20260614_184058_warp-vs-cpu`):

| particles | warp steps/s | cpu steps/s | warp advantage | cpu CPU-time | cpu peak RAM |
|---|---|---|---|---|---|
| 200 | 6.81 | 6.25 | 1.09× | 8.4 s | 34 GiB |
| 600 | 6.25 | 3.60 | 1.74× | 20.4 s | 48 GiB |
| 1000 | 5.63 | 2.42 | **2.33×** | 35.9 s | 66 GiB |

**Meaning.** At small particle counts the two are nearly tied — the GPU is
underused and launch overhead dominates. As particles grow the CPU degrades
roughly linearly (it loops over worlds on one core: CPU-time and host RAM both
balloon), while the GPU stays nearly flat because it runs the worlds in parallel.
The crossover is real and widens with scale. The CPU's exploding RAM (34→66 GiB)
is the other half of the story: CPU MuJoCo allocates per-world state on the host,
so it is memory-bound as well as compute-bound.

**How to read it.** Use this plot to justify the GPU backend and to identify the
particle count above which GPU is unambiguously worth it (here, a few hundred).

---

## 2. `warp-particles` — single-GPU scaling and saturation

**Question.** On one GPU, how does throughput scale with particle count, and where
does the GPU saturate?

**Config.** Local, single worker, warp/cuda, particles 1000…3000.

**What the data shows** (`20260614_185412_warp-particles`):

| particles | steps/s | world-steps/s | peak VRAM |
|---|---|---|---|
| 1000 | 5.67 | 5 668 | 704 MiB |
| 2200 | 4.36 | 9 584 | 770 MiB |
| 3000 | 3.60 | **10 786** | 794 MiB |

**Meaning.** steps/s falls (each step does 3× the work at 3000 vs 1000), but
**world-steps/s keeps rising** — 5.7k → 10.8k — so the GPU is *not yet saturated*
at 3000 particles: it is still amortizing fixed per-step cost over more worlds.
The point where world-steps/s flattens is the saturation knee; this sweep has not
reached it. VRAM barely moves (704→794 MiB) because particle state is tiny next to
the baked-in robot model — so memory is not the limit here; per-step latency is.

**How to read it.** Pick the operating particle count from this curve: more
particles = better statistical accuracy *and* better engine utilisation, until
world-steps/s plateaus. Push the sweep past 3000 to find the knee.

---

## 3. `warp-nodes` — distributed scaling (workers as nodes)

**Question.** Does sharding a fixed problem across more nodes increase throughput?

**Config.** Distributed (Ray), warp/cuda, **500 particles fixed**, 1–3 nodes,
0.25 GPU per node. Each Ray worker stands in for a node, hence the "nodes" label.

**What the data shows** (`20260614_190543_warp-nodes`):

| nodes | steps/s | GPU util | peak VRAM | CPU-time |
|---|---|---|---|---|
| 1 | 7.08 | 8 % | 1.13 GiB | 117 s* |
| 2 | 7.61 | 57 % | 1.42 GiB | 26 s |
| 3 | 7.62 | 87 % | 1.74 GiB | 39 s |

\* Node-1 run paid a large cold start (warmup 959 ms, Ray init/compile) — the
first distributed run in a session is not representative.

**Meaning.** Throughput is **flat** from 1→3 nodes. With only 500 particles, each
added node gets ~500/N particles — a tiny shard — so the per-step cost is dominated
by coordination (scatter state out, gather likelihoods back, Ray RPC) rather than
simulation. Adding nodes does not buy throughput here; it *costs* resources: VRAM
grows (each actor loads its own CUDA context + model) and rising GPU util (8→87 %)
reflects more fractional contexts resident, not more useful work.

**How to read it.** This is the expected signature of a problem that is **too small
to shard**. The lesson for the paper: distributed scaling pays off only when the
per-node shard is large enough that simulation dominates communication — increase
particles before increasing nodes. It is the honest counter-point to use case 2.

---

## 4. `workers-resources` — physical resource cost of scaling out

**Question.** How much RAM, VRAM, CPU-time, and GPU memory does each additional
worker consume at a constant problem size?

**Config.** Distributed, warp/cuda, **200 particles fixed**, workers 2/4/6/8,
0.25 GPU per worker. Reports **absolute** quantities (bytes, CPU-seconds), not
percentages — see `resources.csv` and the 2×2 `resources_by_workers.png`.

**What the data shows** (`20260614_191621_workers-resources`, partial — only the
2-worker point completed; re-run for the full 2/4/6/8 sweep):

| workers | RAM | VRAM | CPU-time | GPU util |
|---|---|---|---|---|
| 2 | 11.0 GiB | 1359 MiB | 25.2 s | 48 % |

**Meaning.** The four panels separate the two kinds of cost:

- **RAM / VRAM** — memory footprint. VRAM is expected to grow roughly linearly
  with workers (one CUDA context + model copy per actor); RAM is host-wide.
- **CPU-time** — total CPU-seconds across controller + workers; the true compute
  cost, process-accurate (unlike CPU utilisation %, which is host-wide and noisy).
- **GPU memory used vs capacity** — shows headroom before VRAM becomes the cap on
  how many fractional workers fit on one GPU.

**How to read it.** This use case answers "what does scale-out *cost*", to pair
with use case 3's "what does scale-out *buy*". The non-percentage framing is
deliberate: percentages hide whether you are near a hardware ceiling. Watch VRAM
against capacity to find the maximum worker count per GPU.

> Note on GPU metrics: VRAM (memory) is a true high-water mark. There is no
> absolute GPU-*compute* metric — GPU utilisation is only available as a percent
> (and reads 0 without NVML/nvidia-smi), so "physical GPU usage" here means memory.

---

## 5. `resample-throughput` — the cost of resampling (per-run)

**Question.** Do resampling steps measurably slow the loop?

**Config.** Reads one run's `result.json`. Per-step scatter: x = resample-phase
time (ms), y = instantaneous steps/s, coloured by whether the step resampled, with
the Pearson correlation annotated.

**What the data shows.** In a typical 100-step warp run only ~3 steps resample
(`resample_ess_ratio = 0.5` triggers it rarely), and the resample phase costs
~2.5 ms against a ~150 ms step — i.e. **~1–2 % of step time**.

**Meaning.** Resampling is cheap for this problem; it is not a throughput
bottleneck, and any per-step throughput dips are driven by other phases. A strong
negative correlation would indicate resampling stalls the loop (worth optimising);
a near-zero correlation, as seen here, means it is in the noise.

**How to read it.** Use it to rule resampling in or out as a bottleneck before
optimising it. Here it is ruled out.

---

## 6. `estimation` — filter correctness (per-run)

**Question.** Does the filter converge to the true value, and how confident is it?

**Config.** Reads one run's `result.json`. Two panels: estimate trajectory with a
±1 std band against the true mass; relative error (%) per step.

**What the data shows.** The estimate locks onto the true mass (1.200 kg) within a
handful of steps; the ±1 std band shrinks as evidence accumulates; final absolute
error is ~1e-4–1e-3 kg (relative error well under 0.1 %).

**Meaning.** This is the **sanity check that the math is right** — throughput
numbers are meaningless if the estimator is wrong. The shrinking std band is the
filter gaining confidence; the decaying relative error is convergence. A band that
never shrinks, or error that plateaus high, would indicate particle depletion or a
mis-specified likelihood.

**How to read it.** Always pair a throughput claim with this plot: "fast *and*
correct". It also visualises the speed/accuracy trade-off when you change particle
count or `resample_ess_ratio`.

---

## 7. `latency-spans` — where `run()` spends time (per-run)

**Question.** What is the end-to-end latency budget of one filter step, broken into
named stages — a trace view for the paper?

**Config.** Reads one run's `result.json`. Sequential cumulative spans (like an
OpenTelemetry trace), averaged over steady-state steps:
State sync → Physics rollout → Likelihood eval → Weight update → Resampling →
Filter overhead → Orchestration.

**What the data shows** (warp local, 2000 particles; ~153 ms/step):

| span | time | share |
|---|---|---|
| **State sync** | 123 ms | **80 %** |
| Likelihood eval | 14 ms | 9 % |
| Physics rollout | 13 ms | 8 % |
| Resampling | 2.5 ms | 2 % |
| Weight update | 0.1 ms | <1 % |

**Meaning.** **State synchronisation dominates** — the host↔device transfer of
particle state in and out of the simulation each step costs ~80 % of the step,
while the actual physics rollout and likelihood are cheap. This is the single most
actionable finding in the suite: the optimisation target is the sync path (keep
state resident on the device), not the physics or the math.

**How to read it.** This is the "profile" that tells you what to optimise next. Read
it together with the caveat below.

> Caveat: per-step resource sampling adds a ~50 ms CPU-utilisation read that is
> attributed to **Orchestration**. For a clean latency trace, generate the source
> run with `--no-sampling` (`peak_gpu_*` then read 0, which is fine for a latency
> profile).

---

## Cross-cutting conclusions

- **GPU wins by parallelism, not per-step speed** (1 vs 2): steps/s can fall while
  world-steps/s rises — the right metric for engine throughput is world-steps/s.
- **Scale *up* (particles) before scaling *out* (nodes)** (2 vs 3 vs 4): a small
  problem sharded across nodes gains nothing and costs VRAM/coordination; the GPU
  is not saturated until world-steps/s plateaus.
- **The bottleneck is state sync, not compute** (7): host↔device transfer
  dominates the step; the filter math (likelihood, resample, normalise) is a few
  percent combined.
- **Correctness is independent of speed** (5, 6): the estimator converges to ~1e-4
  error and resampling is ~1 % of step time, so throughput optimisation does not
  trade away accuracy.

## Caveats that affect interpretation

- **Warmup**: step 0 (compile/alloc) is excluded from throughput; the first
  *distributed* run in a session also pays Ray init — discard it.
- **Host-wide CPU/RAM**: `peak_cpu_memory_bytes` and `peak_cpu_utilization_pct` are
  whole-node (`/proc/meminfo`, `/proc/stat`), not per-process. `total_cpu_time_seconds`
  (process `rusage`) is the accurate CPU measure.
- **GPU utilisation %** is NVML/nvidia-smi only; it reads 0 under the warp/torch
  fallback even at full load. Treat 0 as "unknown", and use VRAM for physical GPU
  load.
- **Sampling overhead**: resource sampling (on by default) inflates the
  Orchestration span and slightly depresses throughput; disable with `--no-sampling`
  for clean latency traces.
