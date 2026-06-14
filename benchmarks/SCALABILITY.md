# Scalability analysis (staff-engineering view)

A systems-level read of the benchmark data, focused on *how this system scales and
why*. All numbers are fit from the runs in `benchmarks/results/` (2026-06-14).
The headline: a single serial term — host↔device **state sync** — governs both
intra-device (particles) and inter-device (nodes) scaling. Everything below
follows from that one fact.

## 1. The per-step cost model

Fitting median steady-state step time against particle count on a single GPU
(`warp-particles`, 1000–3000 particles) gives a clean linear law:

```
step_ms(N) = 124.4 ms  +  0.0501 ms × N
             └─ fixed ─┘  └── marginal ──┘
```

- **Fixed floor ≈ 124 ms/step**, independent of particle count.
- **Marginal cost ≈ 0.050 ms/particle.**

This is the most important result in the suite, because the `latency-spans` profile
independently attributes **123 ms** of the step to **State sync** (host↔device
transfer of particle state). The fixed term in the regression *is* the state-sync
span. Predict, likelihood, normalise, and resample together are the marginal,
particle-proportional work. So:

> The system has a large constant per-step cost (state sync) and a tiny variable
> cost (the actual physics + math). This is an Amdahl problem: the constant term is
> the serial fraction that bounds all scaling.

## 2. Intra-device scaling (particles on one GPU)

Throughput in world-steps/second is:

```
world_steps_per_s(N) = N × 1000 / (124.4 + 0.0501 × N)
```

which has a hard asymptote as N → ∞:

```
ceiling = 1000 / 0.0501 ≈ 19,960 world-steps/s
```

| particles | world-steps/s | % of ceiling |
|---|---|---|
| 1 000 | 5 732 | 29 % |
| 3 000 (current max) | 10 923 | 55 % |
| 10 000 | 15 992 | 80 % |
| 20 000 | 17 758 | 89 % |

**Read:** the current sweep tops out at **55 % of the device ceiling**. The
**saturation knee — where marginal cost equals the fixed floor — is ≈ 2 480
particles** (`124.4 / 0.0501`); below it you are paying mostly for sync, above it
the GPU starts to dominate. To reach ~90 % of the ceiling you need ~20 000
particles. The sweep stops far short of saturation, so any "max throughput" claim
from the current data understates the hardware.

**Staff implication:** intra-device scaling is *sync-bound, not compute-bound*. The
GPU is not the limit; the per-step host↔device round trip is. The lever is not a
faster kernel — it is **keeping particle state resident on the device** across
steps so the 124 ms term collapses. That single change moves the asymptote, the
knee, and every throughput number.

## 3. Inter-device scaling (nodes / distributed)

`warp-nodes` shards a **fixed 500 particles** across 1–3 Ray actors:

| nodes | steps/s | speedup | parallel efficiency |
|---|---|---|---|
| 1 | 7.08 | 1.00× | 100 % |
| 2 | 7.61 | 1.08× | 54 % |
| 3 | 7.62 | 1.08× | **36 %** |

This is a **strong-scaling failure**, and the cost model says exactly why. At 500
particles the parallelisable work is `500 × 0.050 ms ≈ 25 ms` out of a ~141 ms step
— a **parallel fraction p ≈ 0.18**. Amdahl's law then caps speedup at:

```
S_max = 1 / (1 − p) = 1 / 0.82 ≈ 1.22×   (at infinite nodes)
```

The observed 1.08× at 3 nodes is already near that ceiling. Sharding divides the
25 ms of compute but **cannot touch the ~116 ms serial remainder** (state sync +
Ray scatter/gather/RPC), which is paid per step on every configuration. Adding
nodes shrinks an already-small slice.

Worse, it is **negative ROI on resources**: across 1→3 nodes GPU utilisation rises
8 % → 57 % → 87 % and VRAM 1.13 → 1.74 GiB for **zero throughput gain** — more
fractional CUDA contexts resident, not more useful work. The system consumes
linearly more hardware to stand still.

**Staff implication:** horizontal scaling at this problem size is the wrong tool.
Strong scaling is hopeless while the serial floor dwarfs the shard. Distributed
only earns its keep once the per-node shard is large enough that compute ≳ the
serial floor.

## 4. The regime that *would* scale (weak scaling) — a prediction

The model lets us prescribe the operating point before running it. For an actor to
spend as much time computing as syncing, its shard must satisfy
`0.050 × N_shard ≳ 124` ⇒ **N_shard ≈ 2 500 particles per node** (the same knee as
§2). At that point the parallel fraction crosses 0.5 and additional nodes start
returning real throughput.

Concrete prescription:

- **Weak scaling** (the missing experiment): hold ~2 500 particles *per node* and
  grow nodes — total particles 2.5k, 5k, 7.5k. Throughput should rise roughly
  linearly because each node carries enough compute to amortise its serial floor.
- **Strong scaling** is only worth showing at a large fixed N (≥ ~10 000), not 500.

Until weak scaling and true multi-node (cross-machine, network-real) runs exist,
the suite cannot make a positive distributed-scaling claim — only the (valuable,
honest) negative one above.

## 5. Capacity ceiling

VRAM barely moves with particles on a single GPU (704 → 794 MiB across 1000–3000):
particle state is negligible beside the baked-in robot model. So **single-GPU
particle capacity is bounded by latency, not memory** — you will hit the throughput
asymptote (§2) long before VRAM. In the distributed case VRAM grows with *actor
count* (~per-actor CUDA context + model copy: 1.13 → 1.74 GiB for 1→3 actors), so
**fractional-GPU packing is memory-bound in the actor dimension** — that is the
real limit on workers-per-GPU, and what `workers-resources` is meant to chart
(currently only the 2-worker point completed; re-run for 2/4/6/8).

## 6. Bottom line

1. One serial term — **state sync (~124 ms/step)** — sets the ceiling for both
   scaling axes. It is the only optimisation that matters at the system level.
2. **Single GPU is sync-bound and under-driven**: at 3 000 particles we use 55 % of
   the ~20 k world-steps/s ceiling; the knee is ~2 500 particles.
3. **Distributed strong-scaling fails by design at 500 particles** (Amdahl cap
   1.22×, measured 1.08×, efficiency 36 %) and burns resources for no gain.
4. The **untested winning regime is weak scaling at ≥~2 500 particles/node**; the
   model predicts near-linear returns there.

## 7. What a rigorous scalability section still needs

- **Weak-scaling** sweep (fixed particles-per-node) — the positive result.
- **Strong scaling at large N** (≥10 000) instead of 500 — a fair distributed test.
- **True multi-node** across machines with `placement_strategy=SPREAD` to expose
  network cost; today's "nodes" are co-located fractional-GPU actors.
- **Distributed latency spans** split into serialize / RPC / scatter-gather vs
  compute, to confirm the serial floor is sync+transport (currently inferred).
- **Repeats (N≥3) with error bars** — the speedup/efficiency numbers above are
  single-run; near 1.0× the run-to-run noise may be comparable to the effect.
- **Isoefficiency curve** — particles needed to hold a target efficiency as nodes
  grow; the model predicts it, but it should be measured.
- **Hardware/CUDA provenance** captured per run for reproducibility.
