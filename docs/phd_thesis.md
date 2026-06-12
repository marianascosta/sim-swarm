# SimBay: GPU-Native Distributed Sequential Monte Carlo for Robotic Parameter Estimation

## Thesis Documentation — Compute Efficiency and Mathematical Foundations

> Companion document to `CONTEXT.md` (the engineering specification) and
> `DECISIONS.md` (architectural log). This file is written from a PhD-thesis
> perspective: it formalises the mathematical objects implemented in the
> codebase, derives the cost model for each kernel, and connects every
> equation to the concrete module that realises it.

---

## Chapter 1 — Problem Statement

### 1.1 Estimation problem

Let θ ∈ Θ ⊂ ℝᵈ be a static physical parameter of a manipulated body
(`MASS`, `COM`, `FRICTION`; `d ∈ {1,3,3}` respectively, see
`SceneConfig.parameter` in `src/simbay/inference/config.py`).
Let xₜ ∈ 𝓧 be the latent simulation state of the robot–object system at
discrete time t, uₜ the commanded control, and zₜ ∈ ℝ⁶ the measured
end-effector wrench (3 force + 3 torque).

The generative model is

    xₜ ∼ p(xₜ | xₜ₋₁, uₜ; θ)        (Markov physics, MuJoCo Warp)
    zₜ ∼ p(zₜ | xₜ; θ)              (Gaussian wrench, §1.3)

Goal: recover the posterior

    p(θ | z₁:ₜ, u₁:ₜ) ∝ p(θ) · ∏ₜ p(zₜ | xₜ(θ), θ).

Because xₜ is deterministic given (θ, u₁:ₜ, x₀) under MuJoCo's symplectic
integrator, the parameter posterior collapses to

    p(θ | z₁:ₜ) ∝ p(θ) · ∏ₜ N(zₜ ; ẑₜ(θ), σ²I₆),

with ẑₜ(θ) the simulator's predicted wrench. This is the form the
implementation exploits.

### 1.2 Sequential Monte Carlo formulation

We approximate the posterior by N weighted particles
{(θ⁽ⁱ⁾, log w⁽ⁱ⁾)}ᵢ₌₁ᴺ:

    p̂(θ | z₁:ₜ) = Σᵢ w̃ₜ⁽ⁱ⁾ · δ(θ − θⁿ⁽ⁱ⁾),    w̃ ∝ exp(log w).

Each particle owns a *full* simulated world, an instance of MuJoCo Warp's
`MjData` (1 particle ≡ 1 world; CONTEXT §3.3). System scale: N ∈ [10⁴,
10⁶] across multiple GPUs.

### 1.3 Likelihood

`GaussianWrenchLikelihood` (`src/simbay/physics/measure.py:18`) implements,
for valid particle i,

    log p(zₜ | ẑₜ⁽ⁱ⁾) = − ‖zₜ − ẑₜ⁽ⁱ⁾‖² / (2σ²) + const.

The constant is dropped because all particles share it and weight
normalisation cancels it.

---

## Chapter 2 — Architecture as Cost Model

### 2.1 Three-layer hard separation (CONTEXT §15.1)

| Layer | Module | Cost regime |
|---|---|---|
| **PF Math** | `src/simbay/pf/{normalise,ess,resample,moments,aggregate,convergence}.py` | O(N) reductions, host-side scalars |
| **Simulation Runtime** | `src/simbay/simulation/{warp,mujoco}_simulator.py`, `physics/pipeline.py` | O(N · K_sim) GPU FLOPs (dominant) |
| **Distributed Coordination** | `src/simbay/inference/{orchestrator,transport,shard,resample_dispatch}.py`, `infrastructure/ray_inference.py` | O(S) reduction msgs + O(k) transfers |

`K_sim` is the per-step MuJoCo Warp kernel cost (contact resolution,
implicit Newton, integrator). S = number of shards, k = number of
cross-shard resampled particles. The defining design assumption is

    K_sim ≫ K_likelihood ≫ K_reduce + K_comm,

and CONTEXT §10.3 mandates >80 % wall-clock spent in simulation as a
production-readiness gate.

### 2.2 Two synchronisation barriers per step (CONTEXT §10.2, §14.2)

Per step:

1. Reduction barrier: each shard ships a 7-field constant-size summary.
2. (Conditional) resampling barrier: controller broadcasts O(N) integer
   index map and orchestrates O(k) particle-state transfers.

No third synchronisation point is permitted.

### 2.3 Total per-step cost

Let p = N/S be particles per shard. The per-step time is

    T_step = T_sim(p) + T_lik(p) + T_red_local(p)         (worker, GPU)
           + T_red_global(S)                              (controller)
           + 1[resample] · (T_idx(N) + T_xfer(k))         (controller + comm)
           + T_resample_local(p) on each shard.

The **only** O(p) quantities are kept on-device (CONTEXT §5.2). The
**only** host-bound quantities are O(d) per shard (params posterior
moments, d ≤ 6) and the global O(N) index map during resampling steps.

---

## Chapter 3 — Memory Layout (Bandwidth Argument)

### 3.1 Struct-of-Arrays mandate

CONTEXT §5.1 fixes the per-shard layout (implemented in
`src/simbay/physics/state.py::ShardState`). For a shard of p particles:

| Array | dtype | shape | bytes |
|---|---|---|---|
| `params` | f32 | (p, d) | 4 p d |
| `world_state` | opaque | (p, S_w) | p · S_w |
| `log_weights` | **f64** | (p,) | 8 p |
| `validity_mask` | bool | (p,) | p |
| `predicted_obs` | f32 | (p, 6) | 24 p |

Per-shard footprint:

    M_shard(p) = p · (4d + S_w + 8 + 1 + 24) + M_model.

### 3.2 Why SoA, not AoS

For coalesced GPU memory access in the simulate / mask / likelihood
sweeps, all p threads must read/write contiguous addresses. AoS would
force stride-(4d+S_w+33) accesses per thread, multiplying global-memory
transactions by ~⌈stride / 32 B cache line⌉. At 10⁶ particles this is
the difference between bandwidth-bound and bandwidth-starved.

### 3.3 Float64 weight argument

Log-weights are f64 (CONTEXT §7.2) because at N = 10⁶ the dynamic range
of Gaussian log-likelihoods routinely exceeds 7 decades; in f32 the
ULP at log w ≈ −10⁶ exceeds 0.06 nats, which silently collapses the
softmax onto a single particle ("numerical degeneracy" indistinguishable
from "algorithmic degeneracy"). f64 absorbs this cost (extra 4 N bytes of
device memory) for unconditional safety. Posterior-moment accumulators
are also f64 for the same Kahan-free summation reason.

---

## Chapter 4 — Numerical Algorithms

This chapter formalises the four numerically critical kernels. Each is
implemented by a pure NumPy/Warp function that is independently
unit-testable on CPU (CONTEXT §15.1: PF Math layer has zero device
dependency).

### 4.1 Two-level log-sum-exp

#### 4.1.1 Local pass (per shard, GPU)

For valid particle set V_s ⊆ {1,…,p_s} on shard s, with M_s = max_{i∈V_s}
log w_s⁽ⁱ⁾:

    sum_exp_s    = Σ_{i∈V_s} exp(log w_s⁽ⁱ⁾ − M_s)
    sum_exp_sq_s = Σ_{i∈V_s} exp(2 (log w_s⁽ⁱ⁾ − M_s))

Implemented in
`src/simbay/physics/measure.py::summarise_shard_state` and the
inner kernel of `src/simbay/pf/normalise.py::log_sum_exp_stable`.

#### 4.1.2 Global pass (controller, host)

Let M = max_s M_s. Then

    G        = Σ_s sum_exp_s · exp(M_s − M),
    G_sq     = Σ_s sum_exp_sq_s · exp(2 (M_s − M)),
    log Z    = M + log G,
    ESS      = G² / G_sq.                                   (4.1)

Implemented in `src/simbay/pf/aggregate.py::WeightAlgebra.aggregate_summaries`.

#### 4.1.3 Why the second-moment shift uses 2(M_s − M)

Shifting log w by M_s before squaring the exponential and then
re-shifting by 2 (M_s − M) keeps every intermediate in the regime
exp(·) ∈ [tiny, 1]. A naive `Σ w² / (Σ w)²` in linear space would
underflow at N = 10⁶ for nearly degenerate posteriors (a single ESS = 1
particle dominates). Equation (4.1) is provably equivalent and overflow-
proof for any finite log w.

#### 4.1.4 Effective sample size

Definition: ESS = (Σ w̃ᵢ)² / Σ w̃ᵢ² with normalised weights w̃. The
identity

    ESS = (Σ exp(log w − M))² / Σ exp(2 (log w − M))

is what (4.1) computes — no normalised weights ever touch the
controller during reduction. The full normalised vector is materialised
only on resampling steps (`compute_ess` in `src/simbay/pf/ess.py:14`).

### 4.2 Posterior moments

`compute_posterior_moments` (`src/simbay/pf/moments.py:15`) and the
shard-local accumulators in `summarise_shard_state` compute

    μ_d = Σ_i w̃ᵢ θᵢ,d,
    σ_d² = Σ_i w̃ᵢ θᵢ,d² − μ_d².                            (4.2)

Two-pass moment computation (mean then variance from second moment) was
chosen over Welford because (i) the per-shard summary must be
constant-size (CONTEXT §6.1) — Welford's running M₂ does not telescope
under arbitrary shard partitions, while ⟨wθ⟩ and ⟨wθ²⟩ both linear-add;
(ii) the variance error from the cancellation σ² = E[θ²] − μ² is
bounded by O(ε_mach · max θ²/σ²), which at d ≤ 6 and physically bounded
parameters (mass < 100 kg, etc.) is negligible vs the bias from the
particle approximation itself (O(N⁻¹/²)).

### 4.3 Systematic resampling

Implementation: `src/simbay/pf/resample.py::systematic_resample`.

Algorithm (Kitagawa 1996, Carpenter et al. 1999):

    u ∼ U(0, 1)
    p_j = (j + u) / N, j = 0,…,N−1
    F_i = Σ_{k≤i} w̃_k       (cumulative)
    a(j) = min{i : F_i ≥ p_j}                              (4.3)

Properties exploited here:

- **Variance**: σ²_systematic ≤ σ²_multinomial; the discrepancy between
  empirical and target distributions is O(N⁻¹) for systematic vs O(N⁻¹/²)
  for multinomial (Douc & Cappé 2005). For 10⁶ particles this saves
  three orders of magnitude in MSE on the resampled posterior.
- **Single shared u** ⇒ exactly one RNG call per resampling step;
  reproducibility is determined by `run_seed + step_id`
  (`orchestrator.py:122`). Bitwise reproducibility within one
  shard is guaranteed (CONTEXT §11). Cross-shard reduction order is *not*
  guaranteed reproducible (associativity of float addition fails on GPU).
- **Cost**: O(N) for the cumulative + binary searches via
  `np.searchsorted`, vectorised, host-side — chosen because the
  resampling step is rare (only when ESS < ρ N) and the index map must
  travel back to all workers anyway.

### 4.4 Convergence diagnostic

`ConvergenceMonitor.update` (`src/simbay/pf/convergence.py:22`) computes
a **windowed split-mean variance test** rather than first-order
differencing. With window W and posterior-variance trace V_t:

    A = mean(V_{t−W+1 : t−W/2}),
    B = mean(V_{t−W/2+1 : t}),
    Δ = max_d |B_d − A_d| / (|A_d| + ε).                   (4.4)

`CONVERGED` iff Δ < ε_tol; `NOT_CONVERGING` iff resampling fired in
each of the last W steps. Defaults W = 50, ε_tol = 10⁻⁴ (CONTEXT §13.4).

Why split-mean instead of slope: the variance trace under SMC is itself
a noisy random process with O(N⁻¹/²) fluctuations; a slope estimator on
single samples is dominated by this noise. Halving the window and
comparing means reduces the variance of the test statistic by W/2.

---

## Chapter 5 — Compute Efficiency

### 5.1 Kernel-fusion regime (CONTEXT §4)

Stages 2–6 (simulate → validate → mask → likelihood → assert) are
designed to fuse into a single GPU kernel sequence with no intermediate
device-to-host writes. The architectural ordering invariant is:

> The validity mask must be applied **before** likelihood evaluation.

Any fusion that violates this is rejected at code-review time. The
worker side (`src/simbay/physics/pipeline.py::run_step`) keeps logical
stages as pure functions for testability; physical fusion is a Warp
implementation detail in `src/simbay/simulation/warp_simulator.py`.

### 5.2 Host–device transfer budget per step

Per shard per step the host receives exactly

    7 + 2 d   float64 scalars/arrays = (7 + 2 d) · 8 bytes ≈ 152 B (d=6).

Per shard per step the device receives a step signal + control vector:
O(|u|) bytes. With S = 8 shards this is < 2 kB cross-PCIe per step,
3+ orders below typical PCIe-4 bandwidth, validating the *simulation-
bound* assumption.

Resampling steps additionally transfer the O(N) global index map (8 N
bytes int64) plus the cross-shard particle states. In the worst case
(90 % degeneracy onto one shard, CONTEXT §6.2):

    bytes_xfer ≈ 0.9 N · (S_w + 4d).

For S_w ≈ 4 kB and N = 10⁵ this is ~360 MB; the system must remain
simulation-bound, which yields the design constraint p = N/S ≫
S_w / (PCIe_BW · T_sim_per_step), enforced empirically by the §10.3
benchmark gate.

### 5.3 Per-particle simulation cost (Warp)

`WarpSimulator` (`src/simbay/simulation/warp_simulator.py`) instantiates
**one** batched MuJoCo Warp model with p replicated worlds per shard
(see `_load_model` and `_prepare_for_warp`). Mesh and sphere geoms are
disabled from contact (`geom_contype = geom_conaffinity = 0`) and
no-slip iterations zeroed. This reduces per-particle contact-island
cost from O(n_contacts²) (default MuJoCo solver) to O(n_contacts) with
the Warp-friendly relaxed solver, at the price of slightly biased
contact forces — which the wrench likelihood absorbs into σ².

### 5.4 Process noise as exploration regulariser

`ParameterDynamics.apply_to_first_parameter`
(`src/simbay/simulation/parameter_dynamics.py:36`) injects per-step
Gaussian noise into θ:

    θₜ⁽ⁱ⁾ = clip(θₜ₋₁⁽ⁱ⁾ + ε⁽ⁱ⁾, lower, upper),  ε⁽ⁱ⁾ ∼ N(0, σ_proc²).

This is the **artificial dynamics** trick (Liu & West 2001): for static
parameter estimation, pure SMC degenerates because resampling reduces
particle diversity monotonically. Process noise replaces lost diversity
at the cost of a controlled posterior-variance bias σ_proc² · t. The
seed is offset (`seed + 101`) and per-step deterministic, preserving
reproducibility under fixed `run_seed`.

The full-population draw (`rng.standard_normal(total_particles)`) and
shard-local slicing (`global_particle_offset`) is deliberate: it
guarantees every shard sees noise from the *same global* RNG stream,
making per-shard noise identical regardless of how N is partitioned
across S — a property required for cross-shard reproducibility under
configuration changes.

### 5.5 Worker liveness cost (CONTEXT §9.3)

The worker timeout (`worker_timeout_ms`, default 5 s) is a hard upper
bound on the per-step latency contributed by any single shard. With a
3-strike death policy, the controller proceeds with reduced N rather
than blocking. The marginal cost of a dead shard is one missing entry
in the §4.1 sum: O(1) at the controller, O(0) at peer workers.

---

## Chapter 6 — Correctness Invariants Discharging the Math

The implementation enforces the following at runtime (CONTEXT §12):

| Invariant | Mathematical role | Site |
|---|---|---|
| `Σ shard_count = N` | Conservation of particles under (4.3) | post-resample assert in `Shard.resample` |
| log w finite for all valid i | Precondition of (4.1) | `evaluate_likelihood` checks isfinite, `physics/measure.py:113` |
| `log Z` finite globally | Postcondition of (4.1) | `WeightAlgebra.aggregate_summaries:63` |
| `Σ w̃ = 1 ± 10⁻⁶` | Normalisation fixed point | host assertion in orchestrator |
| Sentinel + checksum on ancestry | Verifies (4.3)'s reassignment is byte-faithful across PCIe | `physics/state.py` (1 % sample in production) |

The 1 % sampling rate of the ancestry checksum (CONTEXT §12.2) is
chosen so that the probability of failing to detect a corruption rate
of κ over W steps is (1 − 0.01 κ)^W; for κ = 10⁻³ and W = 100 the
detection probability is 63 %, which is the design margin.

---

## Chapter 7 — Distributed Execution Backends

### 7.1 Local single-process runtime

`InferenceRuntime` (`src/simbay/inference/runtime.py`) defines the
execution-backend interface with `runtime_local.py` providing the
single-host implementation used in unit and integration tests. All PF
math is exercised in this path on CPU NumPy arrays — the four kernels
of Chapter 4 are byte-identical between local and Ray runtimes.

### 7.2 Ray-cluster runtime

`src/simbay/infrastructure/ray_inference.py` distributes shards across
Ray actors backed by GPU-bound workers. The two synchronisation
barriers of §2.2 are realised as

- `ray.get([actor.step.remote(...) for actor in actors])` — reduction.
- `ray.get([actor.resample.remote(...) for actor in actors])` —
  resampling, only when ESS triggers.

Cross-shard particle transfers are materialised by the controller
(`StepOrchestrator._materialise_transfers`) pulling
`snapshot_particle_transfer` from source workers and pushing
`ParticleTransfer` payloads to destinations — the only path where
world-state bytes touch the host. The path is gated behind the
§6.2 budget.

### 7.3 Cluster bring-up

`bootstrap_k3d_kuberay_run.sh` and `raycluster.yaml.tmpl` provision a
KubeRay cluster (k3d locally, EKS in production); `Makefile` and
`scripts/` automate the pipeline. The full-stack observability bundle
(`monitoring/{prometheus,grafana,loki,promtail,tempo}`) emits the
per-step and per-shard metrics specified in CONTEXT §13.1, which are
the only quantities the analysis chapters of a thesis would consume.

---

## Chapter 8 — Demos as Empirical Validation

Each demo in `demo/` is a self-contained estimation experiment:

| Demo | Estimand | d | Scene |
|---|---|---|---|
| `0-franka-mass-estimation` | mass | 1 | Franka FR3 lifting a box |
| `1-mass-estimation-multiple-objects` | mass | 1 | Multi-object scene, identifiability stress |
| `2-position-estimation-box` | position | 3 | Pure kinematic regression baseline |
| `3-com-estimation-l-shaped-box` | COM | 3 | Asymmetric inertia, anisotropic posterior |
| `4-size-estimation-box` | size | 3 | Geometric parameter through contact wrench |

These produce the per-run posterior, timing, and convergence artefacts
of CONTEXT §13.3 — the ground truth for thesis figures on convergence
rate vs N, posterior calibration, and scaling efficiency.

---

## Chapter 9 — Reading Order for the Reviewer

1. `CONTEXT.md` — engineering specification (the contract).
2. `DECISIONS.md` — architectural log (the *why*).
3. `src/simbay/pf/` — Chapter 4 in code, no device dependency.
4. `src/simbay/physics/{state,pipeline,measure,validate}.py` — the
   shard-local pipeline of CONTEXT §3.3.
5. `src/simbay/simulation/warp_simulator.py` — the dominant cost.
6. `src/simbay/inference/orchestrator.py` and `transport.py` — the two
   barriers of §14.2.
7. `src/simbay/infrastructure/ray_inference.py` — distribution.
8. `demo/*/main.py` — empirical entry points.

---

## Appendix A — Symbol Table

| Symbol | Meaning | Implementation |
|---|---|---|
| N | total particle count | `InferenceConfig.n_particles` |
| S | number of shards | `len(shard_ranges)` |
| p | particles per shard, p = N/S | `ShardState.n_particles` |
| d | parameter dimension | `ShardState.n_params` |
| ρ | ESS resample threshold ratio | `InferenceConfig.resampling_threshold` |
| σ² | wrench measurement variance | `GaussianWrenchLikelihood._variance` |
| σ_proc | parameter process-noise std | `ParameterDynamics.process_noise_std` |
| W, ε_tol | convergence window, tolerance | `ConvergenceMonitor` |
| log Z | global log-normaliser, eq. (4.1) | `WeightAlgebra.aggregate_summaries` |
| ESS | effective sample size | `compute_ess` |

---

## Appendix B — Cost Summary Table

| Stage | Per-step cost | Memory traffic | Sync? |
|---|---|---|---|
| Predict + simulate (per shard) | O(p · K_sim) | device only | no |
| Validate + mask (per shard) | O(p) | device only | no |
| Likelihood (per shard) | O(p · 6) | device only | no |
| Local reduction (per shard) | O(p) | (7 + 2d) f64 to host | **yes** (barrier 1) |
| Global aggregation (controller) | O(S) | host scalars | no |
| Systematic resample (controller) | O(N) | O(N) int64 to workers | **yes** (barrier 2, conditional) |
| Cross-shard transfer | O(k · S_w) | device↔host↔device | conditional |

The system is correct iff every cell of column 1 stays within its row;
it is *fast* iff the Predict+Simulate row dominates the wall-clock —
the §10.3 benchmark gate.
