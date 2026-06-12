# GPU-Native Distributed SMC Inference over MuJoCo Warp

## Specification for Robotic Parameter Estimation

**Version:** 2.0 — Revised following staff-level engineering review
**Scope:** Online estimation of static physical properties (mass, centre of mass, friction) from force/torque signals.

---

## 1. Project Focus

Closed-loop inference pipeline:

```
uₜ → simulation → ẑᵢ → likelihood(zₜ, ẑᵢ) → weights → resample
```

- Physics simulator is the generative model.
- Particle filter is the inference engine.
- Each particle corresponds to exactly one independent simulated world.
- Primary workload is batched physics simulation (dominant cost).
- System target: 10⁴–10⁶ particles across multiple GPUs.

---

## 2. Robotics Domain Purpose

Robotics requires accurate physical parameters for force control, grasp stability, and trajectory planning under load. Real signals are noisy, partial, and affected by contact dynamics.

**Approach:** Run many simulated hypotheses in parallel, compare predicted wrench against measured wrench, and infer parameters via Bayesian filtering.

**Output per run:**

- Posterior distribution over parameters.
- Point estimate (weighted mean).
- Uncertainty estimate (weighted variance).
- Convergence diagnostic (see §13.4).

---

## 3. Architectural Roles

### 3.1 Controller: Weight Aggregator

A single process responsible for:

- Receiving per-shard reduction summaries.
- Computing global log-normalisation constant.
- Computing effective sample size (ESS).

This component contains pure arithmetic over scalar summaries. It holds no simulation state and performs no I/O beyond receiving reduction payloads.

### 3.2 Controller: Resampling Coordinator

A single process (may share a host with the weight aggregator) responsible for:

- Evaluating the resampling condition (ESS < threshold).
- Constructing global resampling indices (systematic resampling).
- Partitioning indices by shard and issuing transfer directives.

This component owns the resampling decision. It does not modify particle state directly — it produces an index map that workers consume.

**Rationale for split:** The weight aggregator is numerically sensitive, stateless, and independently testable with synthetic shard summaries. The resampling coordinator is stateful (it must know the shard topology) and involves coordination logic. Combining these in a single class would produce a unit that is both numerically critical and coordination-critical, making failures harder to isolate.

### 3.3 Workers

Each worker owns a shard of particles and executes a fixed pipeline per step:

1. **Predict** — apply control input to particle parameters (if applicable).
2. **Simulate** — execute batched MuJoCo Warp forward pass.
3. **Validate** — check simulation outputs for invalidity (NaN, divergence, constraint violation). Produce a boolean validity mask.
4. **Mask** — apply the validity mask to exclude invalid particles from all downstream computation.
5. **Evaluate likelihood** — compute log-likelihood of observed measurement given each valid simulated output.
6. **Assert weight finiteness** — verify all log-weights are finite after likelihood evaluation (see §12.3).
7. **Summarise locally** — compute the minimal shard-level summary payload for transmission.

Workers do not communicate with each other. Workers do not hold global state.

---

## 4. Worker Pipeline: Stage Boundaries

The seven stages in §3.3 are listed in the order they must execute. The first four stages (predict, simulate, validate, mask) and the fifth (likelihood) represent distinct computational responsibilities with distinct failure modes:

- Simulation failures (NaN, divergence) are physics failures.
- Likelihood failures (NaN weights, numerical overflow) are inference failures.

**Implementation guidance:** Stages 2–6 (simulate through weight-finiteness assertion) should be implemented as a single GPU kernel sequence where possible, to avoid unnecessary global memory writes between stages. The logical separation exists for testability and debuggability; it does not mandate separate kernel launches. Kernel fusion decisions must be justified by profiling (see §10), but the architecture explicitly encourages fusing these stages where the profiling supports it.

**Mandatory constraint:** The validity mask (stage 3) must be applied before likelihood evaluation (stage 5). No kernel fusion may violate this ordering. If simulation and likelihood are fused, the mask check must appear in the fused kernel between the two computations.

---

## 5. Memory Layout

### 5.1 Struct-of-Arrays (SoA) Layout

All particle state is stored in struct-of-arrays format. Each field (parameter values, simulation state, log-weights, validity masks) is a contiguous array indexed by particle ID within the shard.

**Rationale:** SoA enables coalesced GPU memory access when all particles execute the same operation (which they do in every pipeline stage). AoS would force strided access for every vectorised operation, wasting memory bandwidth at the scale this system targets.

**Concrete layout per shard:**

| Array | Type | Shape | Notes |
|---|---|---|---|
| `params` | float32 | (n_particles, n_params) | Estimated physical parameters |
| `world_state` | opaque | (n_particles, state_size) | MuJoCo Warp simulation state |
| `log_weights` | float64 | (n_particles,) | Log-space weights; float64 for numerical stability |
| `validity_mask` | bool | (n_particles,) | True if simulation output is valid |
| `predicted_obs` | float32 | (n_particles, obs_dim) | Simulated observations (wrench) |

### 5.2 Device Residency

All arrays in §5.1 remain GPU-resident. Transfer to host occurs only for:

- Shard reduction summaries (7 scalars per shard per step).
- Resampling indices (O(k) integers, only during resampling).
- Observability metrics (see §13).
- End-of-run posterior extraction.

No per-step bulk device-to-host transfer of particle state or observations.

### 5.3 Memory Budget

Per-shard memory consumption:

```
shard_bytes = n_particles × (n_params × 4 + state_size + 8 + 1 + obs_dim × 4)
```

One batched MuJoCo Warp model is instantiated per shard (not per particle). Memory scales linearly with particles per shard, plus a fixed overhead for the model.

---

## 6. Communication Model

Communication is limited to two operations. Any communication beyond these two operations is a design violation.

### 6.1 Reduction (constant-size per shard)

**Purpose:** Global log-weight normalisation and ESS computation.

**Required fields per shard (exactly these, no more):**

| Field | Type | Description |
|---|---|---|
| `log_weight_max` | float64 | max(log wᵢ) over valid particles in shard |
| `sum_exp` | float64 | Σ exp(log wᵢ − local_max) over valid particles |
| `sum_exp_sq` | float64 | Σ exp(2 × (log wᵢ − local_max)) over valid particles |
| `valid_count` | uint32 | Number of valid particles in shard |
| `invalid_count` | uint32 | Number of invalid particles in shard |
| `weighted_param_sum` | float64[n_params] | Σ wᵢ × θᵢ (normalised locally), for posterior mean |
| `weighted_param_sq_sum` | float64[n_params] | Σ wᵢ × θᵢ² (normalised locally), for posterior variance |

**Decision on posterior moments:** Posterior mean and variance are always computed during reduction. They are required fields, not optional. The cost is negligible (two additional float64 arrays of size `n_params`, which is typically 1–6), and making them optional introduced ambiguity about whether the controller or the workers owned posterior computation. The controller aggregates the shard-level moments into global posterior estimates. This eliminates a class of divergence bugs where moments are sometimes computed and sometimes not.

**Prohibited in reduction payload:** particle parameter values, world state buffers, sensor arrays, full likelihood vectors, raw observation arrays.

### 6.2 Resampling (targeted, O(k))

**Purpose:** Reassign particles after ESS degeneracy.

**Rules:**

- If a particle's resampled index maps to the same shard → no communication. Local buffer copy only.
- If a particle's resampled index maps to a different shard → transfer the source particle's **resampling state** from the source shard to the destination shard.

**Definition of resampling state:** The resampling state is the minimum data required to resume simulation from the source particle's current position. This consists of:

| Component | Type | Size |
|---|---|---|
| `params` | float32[n_params] | Parameter vector (4–24 bytes typical) |
| `world_state` | opaque[state_size] | Full MuJoCo Warp simulation checkpoint |

The `world_state` size depends on the MuJoCo model complexity. For typical manipulation scenes, this is in the range of 1–10 KB per particle. At high degeneracy (e.g., 90% of particles collapse to one shard), cross-shard transfer volume is approximately `0.9 × n_particles × (state_size + n_params × 4)`. The system must remain simulation-bound, not transfer-bound; if profiling shows otherwise, increase particles per shard to reduce the cross-shard ratio.

---

## 7. Numerical Requirements

### 7.1 Global Log-Space Normalisation

All weight arithmetic operates in log-space. Computing log Σᵢ exp(wᵢ) across shards requires numerical stability via the log-sum-exp identity.

**Per-shard computation (on GPU, before reduction):**

```
local_max = max(log_weights[valid_mask])
shifted = log_weights[valid_mask] - local_max
local_sum_exp = sum(exp(shifted))
local_sum_exp_sq = sum(exp(2 * shifted))
```

**At controller (on host, after reduction):**

```
global_max = max(shard.log_weight_max for shard in shards)
global_sum = sum(shard.sum_exp * exp(shard.log_weight_max - global_max) for shard in shards)
log_normaliser = global_max + log(global_sum)
```

ESS is computed from the analogous two-level aggregation of `sum_exp` and `sum_exp_sq`.

### 7.2 Weight Type

Log-weights are stored and transmitted as float64. Float32 is insufficient: at 10⁶ particles, the dynamic range of log-likelihoods can exceed float32 precision, causing silent weight collapse independent of algorithmic degeneracy.

---

## 8. API Design

### 8.1 Configuration Separation

The API separates domain configuration from inference configuration. Users construct two objects:

**SceneConfig** (domain inputs):

| Field | Type | Required | Description |
|---|---|---|---|
| `mjcf_path` | str | yes | Path to MuJoCo scene definition |
| `object_name` | str | yes | Name of the target body in the scene |
| `parameter` | enum | yes | Physical property to estimate: `MASS`, `COM`, `FRICTION` |

**InferenceConfig** (algorithm parameters):

| Field | Type | Required | Default | Description |
|---|---|---|---|---|
| `n_particles` | int | yes | — | Total particle count across all shards |
| `resampling_threshold` | float | no | 0.5 | ESS ratio below which resampling triggers (multiplied by n_particles) |
| `prior_bounds` | tuple[float, float] | no | property-dependent | Uniform prior bounds |
| `max_steps` | int | no | 1000 | Maximum inference steps |

**Rationale for separation:** `SceneConfig` changes per experiment (different robots, objects, sensors). `InferenceConfig` changes per tuning run. Coupling them forces users to re-specify the scene when adjusting algorithm parameters, and vice versa.

### 8.2 Measurement Model Defaults

The default measurement model is always Gaussian wrench likelihood.

| Parameter | Default Measurement | Default Likelihood |
|---|---|---|
| `MASS` | 6-axis wrench (force/torque) | Gaussian, diagonal covariance |
| `COM` | 6-axis wrench (force/torque) | Gaussian, diagonal covariance |
| `FRICTION` | 6-axis wrench (force/torque) | Gaussian, diagonal covariance |

If additional parameters are added in the future, they use the same default unless the caller supplies an explicit `LikelihoodEvaluator`.

### 8.3 Measurement Model Plugin Interface

Advanced callers may replace the default likelihood by passing an explicit `LikelihoodEvaluator`. The wrapped measurement model is a callable with the following signature:

```python
def measurement_model(
    predicted_obs: Any,   # (n_particles, obs_dim), GPU-resident
    actual_obs: Any,      # (obs_dim,), GPU-resident
    validity_mask: Any,   # (n_particles,), GPU-resident
) -> Any:                 # (n_particles,) log-likelihoods, GPU-resident
```

**Contract:**

- The function receives only valid particles (masked by `validity_mask`).
- The function must return log-likelihoods (not raw likelihoods).
- The function must return finite values for all valid particles (the system asserts this after the call).
- The function must not modify its inputs.
- The function executes on GPU. Host-side measurement models are not supported.

This interface sits at the boundary between the particle filter math layer and the domain layer. Users cannot modify the PF internals (weight normalisation, ESS computation, resampling logic), the simulation runtime, or the distributed coordination. They can replace what the system compares against observed data.

### 8.4 Session Lifecycle

The inference session has an explicit lifecycle with defined states:

```
CREATED → INITIALISED → RUNNING → (PAUSED) → COMPLETED / FAILED
```

| Transition | Trigger | Effect |
|---|---|---|
| CREATED → INITIALISED | `session.initialise()` | Allocates GPU memory, instantiates MuJoCo models, samples prior, validates configuration. |
| INITIALISED → RUNNING | `session.run()` or `session.step()` | Begins inference loop. `run()` executes to completion; `step()` advances one step. |
| RUNNING → PAUSED | `session.pause()` | Completes current step, halts loop. State is inspectable. |
| PAUSED → RUNNING | `session.resume()` | Continues from current step. |
| RUNNING → COMPLETED | ESS convergence or max_steps reached. | Posterior extracted, metrics flushed, GPU memory retained until `shutdown()`. |
| RUNNING → FAILED | Unrecoverable error (see §9). | Error logged, GPU memory retained for inspection until `shutdown()`. |
| any → (released) | `session.shutdown()` | Releases all GPU memory, flushes all logs, writes final checkpoint. |

**`shutdown()` is always safe to call** from any state, including after a failure. It is idempotent.

---

## 9. Fault Handling

### 9.1 Invalid Simulation Outputs

Invalid worlds (NaN outputs, diverged simulations, constraint violations) are expected during normal operation. They are not errors — they are a consequence of exploring parameter space.

**Handling:**

- **Detect** — the validity check (§3.3 stage 3) flags invalid particles via the boolean mask.
- **Count** — `invalid_count` is tracked per shard per step as a required reduction field.
- **Exclude** — invalid particles receive log-weight = −∞, excluding them from normalisation and posterior computation.
- **Log** — invalid particles are logged at `WARN` level (not `ERROR`) with structured context: shard ID, step number, particle indices, failure type (NaN, divergence, constraint).

`ERROR` level is reserved for conditions that threaten inference integrity, not for expected particle invalidity.

### 9.2 Shard Degradation Thresholds

| Condition | Level | Action |
|---|---|---|
| Any invalid particles in shard | WARN | Log count and rate. Continue. |
| >50% of shard particles invalid | WARN (elevated) | Log warning with shard ID. Controller flags shard as degraded in health summary. Continue. |
| 100% of shard particles invalid | ERROR | Shard returns `valid_count=0`. Controller excludes shard from weight aggregation for this step. Log at ERROR with full shard context. |
| >50% of total particles invalid (across all shards) | ERROR | System logs a degradation alert. Inference continues but the health summary is marked `DEGRADED`. Posterior estimates from this run should be treated with caution. |
| All particles across all shards invalid | FATAL | Inference cannot continue. Session transitions to FAILED. Full diagnostic dump: step number, per-shard invalid counts, last valid ESS, parameter bounds. |

**Shard with `valid_count=0`:** The controller treats this shard as contributing zero weight mass for this step. Its `log_weight_max` and `sum_exp` fields are ignored (not set to zero — ignored entirely to avoid contaminating the log-sum-exp computation). The shard's particles remain allocated and will participate in the next step if resampling assigns new ancestry to them.

### 9.3 Worker Liveness

Workers must return their reduction summary within a configurable deadline (`worker_timeout_ms`, default: 5000ms) after receiving the step signal. If a worker does not respond within the deadline:

- The controller logs at `ERROR` with the shard ID and step number.
- The controller proceeds with the remaining shards for this step.
- The timed-out shard's particles are treated as invalid for this step (equivalent to `valid_count=0`).
- If the worker responds after the deadline, the late response is discarded (the step has already advanced).
- If a worker misses 3 consecutive deadlines, the controller marks it as `DEAD` and stops sending it step signals. Its particle allocation is not redistributed (particle count decreases). This is logged at `FATAL`.

Particle redistribution after worker death is out of scope for this version. The system degrades gracefully by reducing effective particle count.

### 9.4 NaN Detection Placement

NaN checks occur at exactly two points in the worker pipeline:

1. **After simulation, before masking (stage 3).** This catches physics-level NaNs (diverged integrator, invalid contact). The check sets the validity mask.
2. **After likelihood evaluation, before local reduction (stage 6).** This catches inference-level NaNs (numerical overflow in likelihood, division by zero). This is an assertion: any NaN in log-weights after likelihood on valid particles is a bug in the measurement model, and the system must abort that shard's step with an `ERROR`.

NaN checks are implemented as a single-pass reduction (max absolute value or `isfinite` reduction) on GPU. They do not require device-to-host transfer.

---

## 10. Performance Requirements

### 10.1 Execution Model

- Simulation dominates runtime. All other pipeline stages (masking, likelihood, reduction) must be negligible relative to simulation cost.
- Batched MuJoCo Warp execution only. No per-particle Python loops. No per-particle kernel launches.
- No per-step worker creation. Workers are long-lived processes initialised once.
- Throughput scales linearly with GPU count (verified by benchmark, see §10.3).

### 10.2 Host-Device Synchronisation

**Critical constraint:** Within the inner inference loop, host-device synchronisation is permitted only at two points:

1. **After local summary construction** — to transfer the minimal shard summary payload to the host controller.
2. **After resampling decision** — to transfer resampling indices from the host controller to workers.

No other host-device synchronisation may occur within the step loop. In particular:

- The ESS threshold check happens on the host (it operates on scalar shard summaries, not GPU arrays).
- Observability metrics are buffered on-device and flushed asynchronously, not synchronously per step.
- If profiling reveals that host round-trip latency dominates, the ESS check and resampling index construction should be moved to GPU. This is a deferred optimisation, not an initial requirement, but the architecture must not preclude it.

### 10.3 Scaling Verification

Before the system is considered production-ready, the following benchmarks must pass:

| Metric | Requirement |
|---|---|
| Single-GPU step time | Dominated by simulation (>80% of wall time) |
| Multi-GPU scaling efficiency | >0.8× linear at 4 GPUs |
| Reduction communication fraction | <5% of step time |
| Cross-shard resampling transfer | <10% of step time at 50% degeneracy |

These are measured, not assumed.

---

## 11. Determinism and Reproducibility

GPU floating-point execution is non-deterministic due to non-associative reduction order. Bitwise reproducibility is not guaranteed and is not a goal.

**Seeded operations:**

| Operation | Seed control |
|---|---|
| Prior sampling (particle initialisation) | Deterministic given seed |
| Systematic resampling (index generation) | Deterministic given seed and weights |
| Measurement noise (if applicable) | Deterministic given seed |

**Non-deterministic operations (GPU reduction order):**

| Operation | Reproducibility |
|---|---|
| Log-sum-exp reduction | Best-effort; results may vary by ULP across runs |
| Likelihood computation (GPU parallel) | Best-effort; depends on Warp execution order |

A single `run_seed` parameter controls all seeded operations. The seed is recorded in the run metadata for post-hoc reproducibility.

---

## 12. Correctness Invariants

These invariants are enforced, not assumed. Each one has a corresponding runtime assertion (enabled in debug mode, sampled in production).

### 12.1 Structural Invariants (every step)

| Invariant | Enforcement |
|---|---|
| `sum(shard_particle_counts) == n_particles` | Asserted after resampling. Violation is FATAL. |
| `shard_particle_count == shard_world_count` (1 particle = 1 world) | Asserted at initialisation and after resampling. |
| `len(resampling_indices) == n_particles` | Asserted before resampling execution. |

### 12.2 Ancestry Invariants (after resampling)

| Invariant | Enforcement |
|---|---|
| `particle[i].params == source_particle[ancestry[i]].params` | Verified via checksum in debug mode: each particle stores a hash of its parameter vector; after resampling, the hash of the destination must match the hash of the source. |
| `particle[i].world_state == source_particle[ancestry[i]].world_state` | Verified by sentinel: a fixed sentinel value is written into a known offset of each world state buffer at initialisation. After cross-shard transfer, the sentinel is checked. Mismatch indicates corrupted transfer. |

**Production mode:** Ancestry checksums are computed but only checked on a random 1% sample of particles per step (configurable). Full checking is enabled in debug and test modes.

### 12.3 Numerical Invariants (every step)

| Invariant | Enforcement |
|---|---|
| All log-weights finite after likelihood | GPU `isfinite` reduction. Violation triggers shard ERROR (§9.4). |
| `log_normaliser` is finite after global aggregation | Host-side assertion. Violation is FATAL (all shards produced invalid weights). |
| Normalised weights sum to 1.0 (within tolerance) | Host-side assertion, tolerance 1e-6. Violation is ERROR with diagnostic dump. |
| Validity mask applied before likelihood | Enforced by pipeline ordering (§4). No runtime check needed — the mask is an input to likelihood, not a separate step. |

---

## 13. Observability

### 13.1 Per-Step Metrics (structured, machine-parseable)

All metrics are emitted as structured key-value records. No free-form log strings for operational data.

**Global (emitted by controller):**

| Metric | Type | Description |
|---|---|---|
| `step` | uint64 | Monotonic step counter. Appears in every log and metric record as correlation ID. |
| `ess` | float64 | Effective sample size after weight normalisation. |
| `ess_ratio` | float64 | ESS / n_particles. |
| `resampled` | bool | Whether resampling was triggered this step. |
| `total_valid` | uint32 | Sum of valid particles across all shards. |
| `total_invalid` | uint32 | Sum of invalid particles across all shards. |
| `step_duration_ms` | float64 | Wall-clock time for entire step. |
| `posterior_mean` | float64[n_params] | Current weighted mean estimate. |
| `posterior_variance` | float64[n_params] | Current weighted variance estimate. |

**Per-shard (emitted by each worker):**

| Metric | Type | Description |
|---|---|---|
| `step` | uint64 | Same step counter (correlation). |
| `shard_id` | uint32 | Shard identifier. |
| `simulate_ms` | float64 | Simulation wall time. |
| `likelihood_ms` | float64 | Likelihood evaluation wall time. |
| `reduce_ms` | float64 | Local reduction wall time. |
| `resample_ms` | float64 | Local resampling wall time (0 if not triggered). |
| `valid_count` | uint32 | Valid particles in this shard. |
| `invalid_count` | uint32 | Invalid particles in this shard. |
| `gpu_memory_allocated_mb` | float32 | Current GPU memory allocation. |
| `gpu_memory_peak_mb` | float32 | Peak GPU memory since last report. |

### 13.2 Step-Level Trace ID

The `step` counter is the correlation ID for the entire system. It is:

- Monotonically increasing (uint64, starts at 0).
- Set by the controller at the start of each step.
- Transmitted to workers as part of the step signal.
- Included in every structured log record, metric emission, and error report from both controller and workers.

To diagnose a specific step, filter all logs and metrics by `step == N`. This produces the complete trace: controller decision, per-shard timings, per-shard health, resampling outcome.

### 13.3 Per-Run Outputs

Every completed (or failed) run produces:

| Output | Format | Description |
|---|---|---|
| Posterior | Array + summary statistics | Final parameter distribution. |
| Timing summary | Structured record | Per-stage timing aggregates (mean, p50, p95, max) across all steps. |
| Health summary | Structured record | Total invalid particles, degradation events, worker timeouts, convergence status. |
| Step log | Structured log file | Full per-step metrics (§13.1) for post-hoc analysis. |

### 13.4 Convergence Diagnostic

The system monitors posterior convergence and reports status in the health summary:

| Condition | Status | Action |
|---|---|---|
| Posterior variance decreasing over last N steps | `CONVERGING` | Normal. |
| Posterior variance stable (< ε change over last N steps) | `CONVERGED` | Can terminate early if configured. |
| Posterior variance not decreasing after N steps and ESS persistently < threshold (resampling every step) | `NOT_CONVERGING` | Health summary flagged. Log at WARN: "Inference may not be converging. Consider widening prior bounds or increasing particle count." |
| ESS = 0 (all particles invalid) | `FAILED` | Session transitions to FAILED (§9.2). |

Default: N = 50 steps, ε = 1e-4 relative change. Both configurable via `InferenceConfig`.

---

## 14. Distributed Systems Constraints

### 14.1 Shard Independence

Workers execute the full predict → simulate → validate → mask → likelihood → assert → reduce pipeline locally, with no inter-worker communication. A worker's computation depends only on:

- Its local particle state.
- The control input for this step (broadcast from controller).
- The resampling indices (from controller, only when resampling is triggered).

### 14.2 Synchronisation Barriers

Exactly two synchronisation points per step:

1. **Reduction barrier** — all workers submit shard summaries; controller aggregates.
2. **Resampling barrier** (conditional) — controller broadcasts resampling indices; workers realign local state.

No other synchronisation is permitted. Workers do not wait for each other. If one worker is slow, others wait only at the reduction barrier (the controller waits for all summaries before proceeding).

### 14.3 No Implicit Coordination

All global decisions (resampling trigger, index computation, convergence evaluation) are made by the controller and communicated explicitly. No worker infers global state from local observations.

---

## 15. Maintainability

### 15.1 Layer Separation

The codebase is organised into three layers with hard boundaries:

| Layer | Responsibility | May depend on |
|---|---|---|
| **PF Math** | Weight normalisation, ESS, resampling index generation, posterior moments. | Nothing (pure functions, no I/O, no device dependency). |
| **Simulation Runtime** | MuJoCo Warp batched execution, validity checking, device memory management. | PF Math (for weight types and contracts). |
| **Distributed Coordination** | Step orchestration, reduction aggregation, resampling dispatch, worker lifecycle. | PF Math (for ESS threshold logic). Does NOT depend on Simulation Runtime. |

**Replaceability test:** The PF Math layer can be tested entirely on CPU with synthetic data. The Simulation Runtime can be replaced with a mock simulator for integration testing. The Distributed Coordination layer can be tested with mock workers returning synthetic reduction summaries.

### 15.2 Code Standards

- No deep inheritance. Composition of focused components.
- No hidden state mutation. Every state change is a method call with a verb name.
- No function that cannot be described in one sentence without "and."
- Flat control flow. Early returns and guard clauses, not nested conditionals.

---

## 16. Extensibility Boundaries

### 16.1 User-Replaceable

| Component | Interface | Constraints |
|---|---|---|
| Measurement model (likelihood) | Callable (§8.3) | Must execute on GPU. Must return finite log-likelihoods for valid particles. Must not mutate inputs. |
| Parameter accessor | Callable | Maps MuJoCo body to estimable property. Must return bounds. |
| Prior distribution | Callable | Samples initial parameter values. Must respect bounds. |

### 16.2 Not User-Replaceable

| Component | Reason |
|---|---|
| Weight normalisation | Numerical stability depends on the specific log-sum-exp implementation. |
| ESS computation | Coupled to weight normalisation. |
| Resampling algorithm | Coupled to distributed index construction and cross-shard transfer. |
| Distributed coordination | Worker lifecycle, reduction protocol, and resampling dispatch are system internals. |
| Simulation runtime | MuJoCo Warp batched execution is tightly coupled to memory layout and device management. |

---

## 17. Engineering Constraints (Summary)

- No abstraction without measured benefit.
- No data transfer via Python loops.
- No device/host transfers outside the two defined synchronisation points (§10.2).
- All critical paths instrumented with structured metrics.
- System must be debuggable under failure: every error includes step ID, shard ID, and enough context to reproduce.
- Particle state is SoA, GPU-resident, float64 for weights.
- Communication is bounded: O(1) scalars per shard for reduction, O(k) state transfers for resampling.
- Kernel fusion is encouraged but must be profiled, not assumed.

---

## Appendix A: Review Decisions Log

This section records each issue raised in the staff-level engineering review and the architectural decision taken.

| # | Issue | Decision | Section |
|---|---|---|---|
| 1 | Controller role overloaded (5 responsibilities) | Split into Weight Aggregator and Resampling Coordinator with distinct responsibilities. | §3.1, §3.2 |
| 2 | Worker conflates simulation and likelihood | Defined 7 explicit pipeline stages with clear ordering and failure-mode separation. | §3.3, §4 |
| 3 | Extensibility contradicts boundary design | Defined explicit plugin interface for measurement model with GPU contract. Clarified what is and is not replaceable. | §8.3, §16 |
| 4 | No kernel fusion strategy | Acknowledged fusion as encouraged, gated by profiling. Defined ordering constraint that fusion must not violate. | §4 |
| 5 | No memory layout specification | Mandated SoA with explicit per-shard table. | §5.1 |
| 6 | Per-step host-device sync not constrained | Defined exactly two permitted sync points. Deferred GPU-side ESS as future optimisation. | §10.2 |
| 7 | Resampling state transfer underspecified | Defined resampling state as params + world_state with size estimates and degeneracy analysis. | §6.2 |
| 8 | No streaming/overlap strategy | Deferred. Architecture does not preclude it. Noted as future optimisation. | §10.2 |
| 9 | "Silent discard at ERROR" is contradictory | Invalid particles log at WARN. ERROR reserved for degradation thresholds. | §9.1, §9.2 |
| 10 | No behaviour when entire shard invalid | Defined: shard excluded from aggregation, particles retained for next step. | §9.2 |
| 11 | No worker timeout/liveness contract | Added worker_timeout_ms with 3-strike death policy. | §9.3 |
| 12 | NaN detection not placed in pipeline | Placed at two explicit points: post-simulation and post-likelihood. | §9.4 |
| 13 | No per-shard observability | Added full per-shard metric table. | §13.1 |
| 14 | No step-level trace ID | Added monotonic step counter as universal correlation ID. | §13.2 |
| 15 | No memory observability | Added per-shard GPU memory metrics. | §13.1 |
| 16 | No convergence diagnostic | Added convergence state machine with configurable thresholds. | §13.4 |
| 17 | Particle count invariant unenforced | Added post-resampling assertion, FATAL on violation. | §12.1 |
| 18 | Ancestry verification unverifiable | Added checksum + sentinel mechanism with production sampling. | §12.2 |
| 19 | Weight finiteness not enforced in pipeline | Added as explicit stage 6 with GPU isfinite reduction. | §3.3, §12.3 |
| 20 | API mixes domain and algorithm config | Split into SceneConfig and InferenceConfig. | §8.1 |
| 21 | Default measurement model implicit | Exhaustive parameter → measurement mapping table. Build-time error if unmapped. | §8.2 |
| 22 | No session lifecycle API | Defined state machine: CREATED → INITIALISED → RUNNING → COMPLETED/FAILED with shutdown(). | §8.4 |
| 23 | Optional posterior moments in reduction | Made required. Cost negligible, eliminates ambiguity. | §6.1 |
| 24 | Redundant memory section | Replaced with concrete memory budget formula. | §5.3 |
| 25 | Determinism stated twice | Consolidated into single section with explicit seeded/non-deterministic operation tables. | §11 |
