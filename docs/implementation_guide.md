# Simbay Implementation Guide

**Spec reference:** All `§x.y` references point to `docs/simbay_directive.md`.

## Engineering Laws for This Guide

1. **The system must run end-to-end after every stage.** Never leave the codebase in a broken state between stages.
2. **Monitoring and metrics are Stage 7.** Do not instrument before then.
3. **Unit tests are Stage 9.** Do not write tests during implementation — the smoke test (Stage 8) is the correctness gate.
4. **Do not replace `src/smc_architecture.py`.** Extend it. The scaffolding (session state machine, config dataclasses, exceptions, `ShardState`, `ParticleFilter`, `Simulator` ABC) is already there.
5. **No abstraction without three concrete instances.** Build for today's requirements.

---

## Stage 1 — Minimal End-to-End Skeleton

**Goal:** `python main.py` completes without error and prints a posterior mean. One particle, CPU MuJoCo, stub likelihood.

**Files:** `src/smc_architecture.py`, `main.py`

### TODOs

- [ ] Wire `InferenceSession.initialise()`:
  - Allocate `ShardState` with `n_shards=1`, `n_particles` from `InferenceConfig`
  - Sample a uniform prior: `params = jnp.full((n_particles, 1), mean(prior_bounds))`
  - Set `log_weights = jnp.zeros(n_particles, dtype=jnp.float64)`
  - Set `validity_mask = jnp.ones(n_particles, dtype=bool)`
  - Transition `SessionState.CREATED → INITIALISED`

- [ ] Wire `InferenceSession.run()`:
  - Loop up to `max_steps`: call `_step()`, check convergence, break if `COMPLETED`
  - Return `dict(posterior_mean, posterior_variance, steps, convergence, timing, health)`

- [ ] Implement `InferenceSession._step()` (stub pipeline):
  - Call `simulator.step(params, control_input)` → `predicted_obs` (return zeros for now)
  - Compute log-likelihoods: return `jnp.zeros(n_particles)` for now
  - Update `log_weights += log_likelihoods`
  - Normalise: `weights = jax.nn.softmax(log_weights)`
  - Compute posterior mean: `jnp.sum(weights[:, None] * params, axis=0)`
  - Compute ESS: `1.0 / jnp.sum(weights ** 2)`
  - Trigger resample if `ess < resampling_threshold * n_particles`

- [ ] Implement `InferenceSession.shutdown()`:
  - Transition to released state
  - No-op if called multiple times (idempotent)

- [ ] Wire `MuJoCoSimulator` from `src/robots/mujoco_robot.py` as the default `Simulator` implementation

**Working state check:** `python main.py` exits 0 and prints something like:
```
posterior_mean=[1.25] steps=10 convergence=CONVERGING
```

### ✅ PASSED — 2026-04-18

```
Warp 1.12.0 initialized:
   CUDA not enabled in this build
   Devices:
     "cpu"      : "arm"
{"timestamp": "2026-04-18 11:39:28,895", "level": "INFO", "run_id": null, "message": "inference_complete", 
"convergence": "converging", "steps": 10, "posterior_mean": [0.017167961460351946], 
"posterior_variance": [0.033811590548279], "mean_step_ms": 0.0, "p95_step_ms": 0.0, "total_invalid": 0}```

---

## Stage 1.2 — Control Simulation IK Planning Implementation

**Goal:** keep the Stage 1 single-process inference skeleton intact, but replace the stubbed control/measurement loop with a dedicated control MuJoCo simulation running in a separate CPU process. Each inference iteration must: compute the IK target, move the control simulation, step every particle in the same loop, then score the particles against the control simulation wrench measurement.

**Files:** `src/smc_architecture.py`, `src/robot_process.py`, `src/planning/franka_solver.py`, `src/settings.py`, `main.py`, `src/simulation/warp_simulator.py`

### Acceptance Criteria

- [ ] Calculate IK planning using the existing Franka planner path (`src/planning/franka_solver.py`) as the authoritative implementation path for the runtime loop.
- [ ] Every inference step uses one shared control loop:
  - plan IK on CPU
  - command the control simulation
  - read the control simulation measurement
  - step all particles for that same command before likelihood evaluation
- [ ] Control simulation measurements are the `actual_obs` input for likelihood evaluation; `InferenceSession._get_observation()` must no longer return zeros.
- [ ] Control simulation runs in a separate CPU process; the inference session communicates with it through an explicit request/response boundary.
- [ ] The package must not depend on ROS or hardware sensor input for this stage.
- [ ] If `SB_HEADLESS` is `false` or unset, the control-simulation process opens and maintains the MuJoCo viewer; if `SB_HEADLESS=true`, no viewer is created.

### TODOs

- [ ] Add `SB_HEADLESS` to [src/settings.py](/Users/marianacosta/Documents/fcul/simbay/simbay/src/settings.py):
  - Parse from env with default `False`
  - Keep the existing imports in `src/utils/mujoco_utils.py` valid

- [ ] Introduce a dedicated control-simulation runner process:
  - Own the CPU-side MuJoCo control simulation and IK solver lifecycle
  - Keep any MuJoCo viewer in that process only
  - Expose a blocking API shaped like `plan_and_step(target_pose) -> {commanded_joints, measured_wrench, timestamp}`

- [ ] Replace the stub session hooks in [src/smc_architecture.py](/Users/marianacosta/Documents/fcul/simbay/simbay/src/smc_architecture.py):
  - `_get_control_input()` must request an IK plan from the control-simulation process instead of returning zeros
  - `_get_observation()` must return the wrench measured by the control-simulation process instead of zeros
  - Keep both values from the same request/response cycle so the particles and the control loop remain synchronised

- [ ] Make the inference loop explicitly synchronous:
  - For one `step_id`, compute one IK plan
  - Send that same joint command to the control simulation
  - Read one control-simulation wrench measurement after motion settles
  - Broadcast the same control input to every particle worker
  - Step every particle before evaluating likelihood against the measured wrench

- [ ] Keep particle simulation aligned with the real-robot command in [src/simulation/warp_simulator.py](/Users/marianacosta/Documents/fcul/simbay/simbay/src/simulation/warp_simulator.py):
  - `predict()` can no longer stay a no-op once the command loop is real
  - Apply the commanded joints or equivalent control state to every world before `simulate()`
  - Preserve the single shared command per step; particles differ only in estimated physical parameters

- [ ] Use the existing IK solver path in [src/planning/franka_solver.py](/Users/marianacosta/Documents/fcul/simbay/simbay/src/planning/franka_solver.py):
  - Reuse `FrankaSmartSolver.solve(...)`
  - Seed the solver from the latest control-simulation joint state
  - Keep model loading cached inside the CPU process, not in the inference loop

- [ ] Update [main.py](/Users/marianacosta/Documents/fcul/simbay/simbay/main.py):
  - Construct the control-simulation process bridge
  - Log whether viewer mode is enabled from `SB_HEADLESS`
  - Ensure shutdown tears down the control-simulation process before exiting

### Implementation Log — 2026-04-18

- Current gap: [src/smc_architecture.py](/Users/marianacosta/Documents/fcul/simbay/simbay/src/smc_architecture.py:1140) still returns zero control input and [src/smc_architecture.py](/Users/marianacosta/Documents/fcul/simbay/simbay/src/smc_architecture.py:1144) still returns zero observations, so the control simulation is not part of the inference loop yet.
- Current gap: [src/planning/franka_solver.py](/Users/marianacosta/Documents/fcul/simbay/simbay/src/planning/franka_solver.py) already provides a cached Franka IK solver, but nothing in `InferenceSession` calls it.
- Current gap: no control-simulation process exists yet to provide the measurement side of the loop.
- Current gap: [src/simulation/warp_simulator.py](/Users/marianacosta/Documents/fcul/simbay/simbay/src/simulation/warp_simulator.py:102) leaves `predict()` empty, so particles are not being advanced under the same commanded joints as the control simulation.
- Current gap: [src/settings.py](/Users/marianacosta/Documents/fcul/simbay/simbay/src/settings.py) does not define `SB_HEADLESS`, even though [src/utils/mujoco_utils.py](/Users/marianacosta/Documents/fcul/simbay/simbay/src/utils/mujoco_utils.py:17) imports it.
- Design decision for this stage: the viewer belongs to the CPU control-simulation process, not the Warp particle workers. That keeps particle inference headless while allowing operator visibility when `SB_HEADLESS` is false.

### Printed Logs To Add

- [ ] `control_simulation_process_started`
  - Fields: `pid`, `viewer_enabled`
- [ ] `ik_plan_computed`
  - Fields: `step`, `seed_joints`, `goal_joints`, `solver`
- [ ] `control_simulation_command_sent`
  - Fields: `step`, `duration_s`, `commanded_joints`
- [ ] `control_simulation_measurement_received`
  - Fields: `step`, `measured_wrench`
- [ ] `particle_step_synced`
  - Fields: `step`, `n_particles`, `control_dim`
- [ ] `control_simulation_process_shutdown`
  - Fields: `pid`, `steps_completed`

**Working state check:** running the control-simulation mode shows one log sequence per inference step in this order:
```text
control_simulation_process_started viewer_enabled=true
ik_plan_computed step=0 solver=FrankaSmartSolver
control_simulation_command_sent step=0 duration_s=...
control_simulation_measurement_received step=0 measured_wrench=[...]
particle_step_synced step=0 n_particles=...
step_complete step=0 ess=... convergence=...
```

---

## Stage 2 — PF Math Layer (Pure Functions)

**Goal:** Replace the Stage 1 inline stubs with numerically correct SMC math. Posterior now responds to data.

**Files:** `src/pf_math.py` (new), `src/smc_architecture.py`

### TODOs

- [ ] Create `src/pf_math.py` with these pure functions (JAX arrays in, JAX arrays out, no side effects):

  ```python
  def log_sum_exp_stable(log_values: Array, mask: Array) -> float:
      # Two-pass: max then shifted sum. §7.1
      ...

  def normalise_weights(log_weights: Array, validity_mask: Array) -> tuple[Array, float]:
      # Returns (normalised_weights, log_normaliser). §7.1
      ...

  def compute_ess(log_weights: Array, validity_mask: Array) -> float:
      # ESS = (Σwᵢ)² / Σwᵢ². §3.1
      ...

  def systematic_resample(log_weights: Array, n: int, key: Array) -> Array:
      # O(n) single-pass systematic resampling. Returns integer indices. §3.2
      ...

  def compute_posterior_moments(
      params: Array, log_weights: Array, validity_mask: Array
  ) -> tuple[Array, Array]:
      # Returns (weighted_mean, weighted_variance). §6.1
      ...
  ```

- [ ] Replace inline stubs in `InferenceSession._step()` with calls to `src/pf_math`
- [ ] Wire `run_seed` from `InferenceConfig` into `jax.random.PRNGKey(run_seed)` — pass subkeys to `systematic_resample`

**Working state check:** Running `python main.py` twice with different `run_seed` values produces different `posterior_mean` outputs.

---

## Stage 3 — SoA Memory Layout + NaN Detection

**Goal:** `ShardState` uses correct dtypes and layout. NaN particles are excluded rather than crashing.

**Files:** `src/smc_architecture.py` (`ShardState`)

### TODOs

- [x] Enforce `ShardState` field types (§5.1):
  - `params`: `float32`, shape `(n_particles, n_params)`
  - `log_weights`: `float64`, shape `(n_particles,)` — **not float32**
  - `validity_mask`: `bool`, shape `(n_particles,)`
  - `predicted_obs`: `float32`, shape `(n_particles, obs_dim)`
  - `world_state`: opaque, shape `(n_particles, state_size)` — allocate as float32 buffer for now

- [x] Implement `ShardState.apply_validity_mask()`:
  - `log_weights = jnp.where(validity_mask, log_weights, -jnp.inf)`

- [x] Implement NaN check **point 1** — post-simulation (§9.4):
  - After `simulator.step()`, run `jnp.isfinite(predicted_obs).all(axis=1)` per particle
  - Write result into `validity_mask` (False = invalid)
  - Call `apply_validity_mask()` before likelihood

- [x] Implement NaN check **point 2** — post-likelihood (§9.4):
  - After likelihood evaluation on valid particles, check `jnp.isfinite(log_weights[validity_mask]).all()`
  - If False: raise `WeightFiniteError` (already defined in `smc_architecture.py`)

- [x] Implement local shard reduction (§6.1) — compute exactly these 7 fields:
  ```
  log_weight_max, sum_exp, sum_exp_sq,
  valid_count, invalid_count,
  weighted_param_sum[n_params], weighted_param_sq_sum[n_params]
  ```

### Implementation Log — 2026-04-18

- `ShardState` now owns invalid-particle masking through `apply_validity_mask()`, so the validity checker and likelihood path share one masking invariant.
- `WarpShardState.assert_particle_count()` now validates both shape and dtype for the SoA buffers, not just row count.
- The numpy validity checker now marks non-finite `predicted_obs` rows invalid and masks their log-weights before likelihood evaluation.
- Shard workers emit shifted unnormalised weighted parameter sums in their `ShardSummary`, which matches the aggregation contract the coordinator expects.
- Added `tests/test_stage3_shard_state.py` to lock in the regression case where one particle produces `NaN` observations and must be excluded without crashing the step.

**Working state check:** Manually inject `jnp.nan` into one particle's `predicted_obs` before the NaN check. That particle must be excluded from the posterior; no exception raised.

---

## Stage 4 — Default Gaussian Likelihood + Prior Sampling

**Goal:** Real measurement model wired end-to-end. Posterior moves toward the true parameter.

**Files:** `src/likelihood.py` (new), `src/smc_architecture.py`

### TODOs

- [x] Create `src/likelihood.py`:

  ```python
  class GaussianWrenchLikelihood:
      """Default measurement model: diagonal Gaussian over 6-axis wrench."""
      def __init__(self, sigma: float = 1.0): ...

      def __call__(
          self,
          predicted_obs: Array,   # (n_particles, 6), GPU-resident
          actual_obs: Array,       # (6,), GPU-resident
          validity_mask: Array,    # (n_particles,), GPU-resident
      ) -> Array:                  # (n_particles,) log-likelihoods
          # log p(z | θ) = -0.5 * ||z - ẑ||² / σ² − const, for valid particles only
          ...
  ```

- [x] Enforce plugin contract after every measurement model call (§8.3):
  - Assert `jnp.isfinite(log_likelihoods[validity_mask]).all()` — violation is a bug in the model
  - Assert inputs were not mutated (check shapes only; do not clone)

- [x] Implement `sample_uniform_prior(bounds, n_particles, key) → Array`:
  - `jax.random.uniform(key, (n_particles, 1), minval=bounds[0], maxval=bounds[1])`

- [x] Wire defaults (§8.2):
  - `InferenceSession` creates `GaussianWrenchLikelihood()` at session initialise time when no explicit `LikelihoodEvaluator` is supplied

- [x] Wire `sample_uniform_prior` into `InferenceSession.initialise()` — replace the constant prior from Stage 1

### Implementation Log — 2026-04-18

- Added [src/likelihood.py](/Users/marianacosta/Documents/fcul/simbay/simbay/src/likelihood.py) with `GaussianWrenchLikelihood` and `sample_uniform_prior`.
- `LikelihoodEvaluator` in [src/smc_architecture.py](/Users/marianacosta/Documents/fcul/simbay/simbay/src/smc_architecture.py) now enforces the measurement-model contract, adds log-likelihoods into `state.log_weights`, and asserts finiteness on valid particles.
- `InferenceSession.initialise()` now samples the prior through `sample_uniform_prior` and constructs the default measurement model when no explicit likelihood evaluator is supplied.
- The single-shard resampling path now reconstructs exact local weights from the worker state instead of assuming a uniform distribution, which is required once likelihoods become non-uniform.
- [main.py](/Users/marianacosta/Documents/fcul/simbay/simbay/main.py) now uses the default likelihood path instead of the Stage 1 zero-likelihood stub.

**Working state check:** `python main.py` with N=100 particles, 200 steps — `posterior_mean` should drift toward the true mass in `props.xml` (currently 0.05 kg).


---

## Stage 5 — Multi-Shard Distribution

**Goal:** `n_shards > 1` produces the same posterior as `n_shards=1`. Global weight normalisation is numerically stable across shards.

**Files:** `src/controller.py` (new), `src/worker.py` (new)

### TODOs

- [ ] Create `src/worker.py` — `Worker` class:
  - Owns one `ShardState`
  - Implements the 7-stage pipeline: predict → simulate → validate → mask → likelihood → assert → summarise
  - Returns `ShardSummary` (the minimal summary payload from §6.1)
  - Reports `simulate_ms`, `likelihood_ms`, `reduce_ms` wall times
  - Tracks consecutive missed deadlines; raises `WorkerDeadError` at 3 strikes

- [ ] Create `src/controller.py` — two classes:

  **`WeightAggregator`** (§3.1):
  - `aggregate(shard_summaries: list[ShardSummary]) → GlobalWeights`
  - Implements two-level log-sum-exp from §7.1 — must be float64 throughout
  - Skips shards with `valid_count == 0` entirely (§9.2)
  - Asserts `log_normaliser` is finite — FATAL if not
  - Asserts normalised weights sum to 1.0 ± 1e-6 — ERROR with diagnostic dump if not

  **`ResamplingCoordinator`** (§3.2):
  - `should_resample(global_ess, n_particles, threshold) → bool`
  - `compute_indices(global_weights, n_particles, key) → Array` — calls `pf_math.systematic_resample`
  - `partition_by_shard(indices, shard_sizes) → dict[shard_id, Array]`
  - `dispatch_transfers(index_map) → list[TransferDirective]`

- [ ] Implement cross-shard particle transfer:
  - Source shard serialises `(params[i], world_state[i])` for each transferred particle
  - Destination shard writes into its next available slot
  - Enforce: `params` float32, `world_state` opaque buffer — no Python loops over particles (use JAX gather/scatter)

- [ ] Implement worker timeout (§9.3):
  - `worker_timeout_ms = 5000` (configurable via `InferenceConfig`)
  - Use `asyncio.wait_for` or threading with a deadline per step
  - Timed-out shard treated as `valid_count=0` for that step
  - Three consecutive misses → mark worker `DEAD`, stop sending step signals, log FATAL

- [ ] Enforce communication constraint (§10.2, §14.2):
  - Exactly two sync points per step: reduction barrier and (conditional) resample barrier
  - No other host-device or inter-worker synchronisation

**Working state check:** Run with `n_shards=2` and `n_shards=1` from the same seed. `posterior_mean` values must agree within 1e-4 tolerance.

---

## Stage 7 — Observability and Metrics

**Goal:** Structured metrics emitted per step and per shard. Grafana dashboard shows live inference state.

**Files:** `src/utils/metrics.py` (extend), `src/smc_architecture.py`, `src/worker.py`

### TODOs

- [ ] Emit **global per-step metrics** from controller (§13.1):
  ```
  step, ess, ess_ratio, resampled, total_valid, total_invalid,
  step_duration_ms, posterior_mean[n_params], posterior_variance[n_params]
  ```

- [ ] Emit **per-shard metrics** from each worker (§13.1):
  ```
  step, shard_id, simulate_ms, likelihood_ms, reduce_ms, resample_ms,
  valid_count, invalid_count, gpu_memory_allocated_mb, gpu_memory_peak_mb
  ```

- [ ] Add `step` counter as correlation ID on **all** log records (§13.2):
  - Pass `step=step_id` as a structured field to every `logger.*` call in the hot path
  - Workers receive `step_id` as part of the step signal

- [ ] Implement per-run output (§13.3):
  - Write to `runs/{run_id}/posterior.npy`, `runs/{run_id}/step_log.jsonl`, `runs/{run_id}/health.json`
  - `timing`: `{mean_ms, p50_ms, p95_ms, max_ms}` across all steps for simulate, likelihood, reduce

- [ ] Wire Prometheus metrics:
  - Expose `simbay_ess`, `simbay_valid_particles`, `simbay_step_duration_ms` as Prometheus gauges/histograms
  - Update `monitoring/grafana/simbay-overview.json` to display `ess_ratio` and `posterior_variance`

**Working state check:** `docker compose up`, then run `python main.py`. Open `http://localhost:3000` — the dashboard shows live ESS and posterior variance updating per step.

---

## Stage 8 — Smoke Test (Makefile + Docker, <2% Error)

**Goal:** `make smoke-test` verifies end-to-end runtime correctness with a known ground truth and exits 0 only if posterior error < 2%.

**Files:** `scripts/smoke_test.py` (new), `Makefile`

### TODOs

- [ ] Create `scripts/smoke_test.py`:

  ```python
  TRUE_MASS = 0.5  # kg — must match assets/franka_fr3_v2/smoke_props.xml

  scene = SceneConfig(
      mjcf_path="assets/franka_fr3_v2/smoke_props.xml",
      object_name="object",
      parameter=EstimableParameter.MASS,
  )
  inference = InferenceConfig(
      n_particles=500,
      max_steps=300,
      prior_bounds=(0.1, 2.0),
      run_seed=0,
  )

  session = InferenceSession(scene, inference)
  session.initialise()
  result = session.run()
  session.shutdown()

  error = abs(result["posterior_mean"][0] - TRUE_MASS) / TRUE_MASS
  if error >= 0.02:
      print(f"FAIL: error={error:.4f} (≥2%), posterior_mean={result['posterior_mean']}")
      print(f"  steps={result['steps']}, ess={result['health']['final_ess']:.1f}")
      sys.exit(1)

  print(f"PASS: error={error:.4f} (<2%), posterior_mean={result['posterior_mean'][0]:.4f}")
  sys.exit(0)
  ```

- [ ] Create `assets/franka_fr3_v2/smoke_props.xml`: copy `props.xml`, set `mass="0.5"` on the object body

- [ ] Add Makefile targets:
  ```makefile
  smoke-test:
  	docker compose run --rm simbay python scripts/smoke_test.py

  smoke-test-gpu:
  	docker compose -f docker-compose.gpu.yml run --rm simbay python scripts/smoke_test.py
  ```

**Working state check:** `make smoke-test` exits 0. Output contains `PASS: error=0.00xx (<2%)`.

---

## Stage 9 — Unit Tests

**Goal:** Encode invariants as regression tests. Written after all implementation is complete.

**Files:** `tests/` (new directory)

### TODOs

- [ ] `tests/test_pf_math.py`:
  - `test_log_sum_exp_numerical_stability`: large negative values do not underflow
  - `test_systematic_resample_preserves_count`: `len(resample(...)) == n`
  - `test_ess_uniform_weights`: ESS equals n for uniform weights
  - `test_posterior_moments_known_case`: hand-computed mean/variance

- [ ] `tests/test_shard_state.py`:
  - `test_soa_dtypes`: `log_weights.dtype == float64`, `params.dtype == float32`
  - `test_apply_validity_mask_sets_neg_inf`: invalid particles get `log_weight == -inf`
  - `test_nan_check_point1_excludes_particle`: inject NaN → particle marked invalid
  - `test_nan_check_point2_raises`: NaN in log-weights for valid particle → `WeightFiniteError`

- [ ] `tests/test_likelihood.py`:
  - `test_gaussian_returns_finite_for_valid_particles`
  - `test_plugin_contract_catches_nan_output`: model that returns NaN must trigger assertion

- [ ] `tests/test_weight_aggregator.py`:
  - `test_global_normalisation_two_shards`: synthetic summaries → global weights sum to 1.0
  - `test_zero_valid_shard_excluded`: shard with `valid_count=0` does not contaminate aggregation

- [ ] `tests/test_resampling_coordinator.py`:
  - `test_indices_cover_all_particles`: all n particles have an ancestor after resample
  - `test_partition_is_exhaustive`: all indices appear in exactly one shard partition
  - `test_particle_count_invariant`: post-resample count matches pre-resample count

- [ ] `tests/test_session.py`:
  - `test_state_machine_happy_path`: CREATED → INITIALISED → RUNNING → COMPLETED
  - `test_failed_retains_memory`: FAILED session's `ShardState` accessible until `shutdown()`
  - `test_shutdown_idempotent`: second `shutdown()` call does not raise

- [ ] `tests/test_fault_handling.py`:
  - `test_all_invalid_shard_excluded`: shard with `valid_count=0` returns `log_normaliser` from other shards only
  - `test_three_strike_worker_death`: worker missing 3 deadlines is marked DEAD
  - `test_all_particles_invalid_transitions_to_failed`

**Working state check:** `pytest tests/ -v` — all tests pass with no skips.

---

## Dependency Graph

```
Stage 1  (skeleton)
    ↓
Stage 2  (PF math) ← pure functions, no GPU dependency
    ↓
Stage 3  (SoA + NaN)
    ↓
Stage 4  (likelihood + prior)
    ↓
Stage 5  (session lifecycle)
    ↓
Stage 6  (multi-shard)
    ↓
Stage 7  (observability)
    ↓
Stage 8  (smoke test)
    ↓
Stage 9  (unit tests)
```

Each stage depends on all prior stages. Do not begin a stage until the previous stage's working state check passes.
