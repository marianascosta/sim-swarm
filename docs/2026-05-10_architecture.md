# SimBay Architecture — Data Flow Through Every Class

**Date:** 2026-05-10
**Scope:** End-to-end map of every class in `src/simbay/`, the data each owns, and how data flows between them across one inference step.

---

## 1. High-Level Picture

SimBay runs **Sequential Monte Carlo (SMC)** to estimate static physical parameters (mass, CoM, friction) of an object grasped by a Franka FR3. Each *particle* is a hypothesis; all particles are stepped in parallel through a batched physics simulator. Per step:

```
target pose ─► IK ─► robot.move_joints ─► robot.get_sensor_reads (zₜ)
                                                │
                                                ▼
                  control_input + zₜ ──► InferenceRuntime.execute_step
                                                │
                                                ▼
   per-shard:  predict → simulate → validate → likelihood → summarise
                                                │
                                                ▼
   coordinator: aggregate → ESS → (maybe) systematic_resample → partition transfers
                                                │
                                                ▼
   per-shard:  scatter incoming particles, sync sim state
                                                │
                                                ▼
                                          StepMetrics
```

Three concentric domains (one-way deps, lower → higher):

| Layer | Module | Role |
|---|---|---|
| 1. PF math | `pf.py`, `physics.py` (likelihood) | Pure numpy; weight algebra, ESS, resampling indices, Gaussian likelihood |
| 2. Simulation runtime | `physics.py` (ABCs), `simulation/*` | Concrete physics: Warp/MuJoCo simulators, shard memory |
| 3. Coordination | `inference/*`, `infrastructure/ray_inference.py` | Session, runtime, orchestrator, Ray actors |

Cross-cutting: `robots.py`, `kinematics.py`, `planning.py`, `mujoco_utils.py`, `observability.py`, `logger.py`, `settings.py`, `plots.py`.

---

## 2. Entry Point — `main.py`

`main()` builds a `SceneConfig` + `InferenceConfig`, instantiates a `MujocoRobot` for the real-side rollout, plans a grasp via `franka_solve` / `plan_linear_trajectory`, then constructs an `InferenceSession` and calls `run_from_sensor_trigger(...)`. Factory closures (`_simulator_factory`, `_shard_state_factory`) decide between `WarpSimulator`+`WarpShardState` and `MuJoCoParticleSimulator`+`ShardState` based on `SB_SIMULATOR`.

---

## 3. Configuration & Domain Types — `inference/config.py`

Pure dataclasses / enums; no behaviour beyond `InferenceConfig.__post_init__` validation. They are the lingua franca passed between layers.

- **Enums.** `EstimableParameter` (MASS, COM_X…), `SessionState`, `ConvergenceStatus`, `WorkerStatus`, `ExecutionBackend` (LOCAL / RAY).
- **`SceneConfig`** — MJCF path, body name, robot home qpos, default object props.
- **`InferenceConfig`** — n_particles, n_shards, prior bounds, ESS ratio, control_dt, measurement noise, convergence window/eps, particle world recording cadence, backend selection.
- **DTOs flowing on the wire:**
  - `ShardSummary` — what a shard returns each step: `log_weights`, `validity_mask`, `predicted_obs` (debug), `n_valid`, timing.
  - `ParticleTransfer` — opaque per-particle world-state payload (`bytes`) used during resampling; produced by `Simulator.snapshot_particle_world_state`.
  - `ParticleWorldSnapshot` — full MJCF + qpos/qvel for offline replay/visualisation.
  - `StepMetrics` / `ShardMetrics` — per-step telemetry (ESS, resample flag, posterior moments, timing breakdown).
  - `RobotStepSample` — `(control_input, actual_obs)` pair that drives one SMC step.
- **Protocols.** `TargetPoseProvider`, `MeasurementModel` (extension points for the session).
- **Exceptions.** `AllParticlesInvalidError` — raised when every shard reports zero valid particles.

---

## 4. Layer 1 — Particle-Filter Math

### `pf.py`

Pure-numpy primitives. No I/O. Every class/function consumes log-weights + validity mask and returns scalars or arrays.

- **Free functions:** `as_bool_mask`, `as_float64`, `sanitise_log_weights` (zeroes out invalid entries), `seed_from_key`, `log_sum_exp_stable`, `normalise_weights` → `(weights, log_norm)`, `compute_ess`, `compute_posterior_moments`, `systematic_resample` → indices.
- **`ConvergenceMonitor`** — sliding window over posterior variance + resample events; `update(...)` returns a `ConvergenceStatus`. Owned by `InferenceSession`.
- **`WeightAlgebra`** — static methods that aggregate a list of `ShardSummary` into global `(weights, log_norm, ess)` and decide `should_resample(ess, ratio, n)`. The "weight aggregator" role from CONTEXT.md §3.1.

### `physics.py` (likelihood half)

- **`GaussianWrenchLikelihood`** — callable: `(predicted_wrench[N,6], measured_wrench[6]) → log_weights[N]`. Owned by `InferenceSession`, passed down to workers as `measurement_model`.
- Free helpers: `compute_finiteness_mask`, `sample_uniform_prior`, `evaluate_likelihood`, `summarise_shard_state`, `propagate`, `validate`, `evaluate`, `summarise`, `run_step` — the canonical worker pipeline reused by both simulators.

---

## 5. Layer 2 — Simulation Runtime

### `physics.py` (ABC half)

- **`ShardState`** — owns the SoA arrays for one shard: `params[N,P]`, `predicted_obs[N,6]`, `log_weights[N]`, `validity_mask[N]`, plus a "resample pending" flag. Memory accounting via `memory_bytes`. `apply_validity_mask`, `scatter_particles(indices, transfers)`, `assert_particle_count` enforce invariants.
- **`Simulator`** (ABC) — five required hooks: `initialise`, `predict`, `simulate`, `synchronise_after_resample`, `snapshot_particle_world_state`. Optional `configure_parameter_dynamics`, `snapshot_particle_world`, `shutdown`. Two concrete impls.

### `simulation/warp_shard_state.py` — `WarpShardState`

Concrete `ShardState` for the Warp backend. Allocates the numpy buffers; lets `WarpSimulator` mirror them onto Warp device arrays. `scatter_particles` writes incoming `ParticleTransfer` payloads into local rows.

### `simulation/warp_simulator.py` — `WarpSimulator`

The GPU path. Wraps `mujoco_warp` so each particle row is a parallel world.
- `initialise` loads the MJCF, prepares it for Warp (`_prepare_for_warp`), allocates `mjw.MjModel`/`MjData`, samples priors via `sample_uniform_prior`, broadcasts particle params into the model (`_apply_scalar_parameter` → `_update_body_mass_cache` / `_update_body_ipos_cache` / `_update_body_position`).
- `predict(state, control_input)` writes ctrl into the Warp ctrl buffer.
- `simulate(state)` steps the Warp world forward; reads sensor wrench out into `state.predicted_obs` (`_extract_wrench` via `_sensor_adr`).
- `synchronise_after_resample` uses gather/scatter Warp kernels (`gather_rows_f32/f64`, `scatter_rows_f32/f64`, `_row_gather_kernel`, `_row_scatter_kernel`) to physically move particle world state along the resample index map. Serialises rows with `_deserialise_transfer_rows`.
- `snapshot_particle_world_state` returns the bytes payload that `ParticleTransfer` wraps.

### `simulation/mujoco_simulator.py` — `MuJoCoParticleSimulator`

CPU reference path. Holds `n_particles` independent `(MjModel, MjData)` pairs in a python list (deep-copied per particle). Same five hooks; `_set_parameter_preserving_state` / `_set_body_mass` / `_set_body_com_x` / `_set_body_position_axis` apply per-particle parameter overrides; `_serialise_world_state` / `_restore_world_state` provide the transfer payloads. Slower but matches Warp output bit-for-bit on tests.

### `simulation/parameter_dynamics.py` — `ParameterDynamics`

Optional jitter applied to the first parameter every predict step (random-walk noise), for parameter-dynamics experiments. `configure(...)` from `Simulator.configure_parameter_dynamics`; `apply_to_first_parameter(params)` mutates in place.

---

## 6. Layer 3 — Coordination

### `inference/worker.py`

- **`Shard`** — the actual worker (one per shard). Owns a `ShardState` + `Simulator` + `MeasurementModel` + `ConvergenceMonitor`. `step(step_id, control_input, actual_obs)` runs `propagate → validate → evaluate likelihood → summarise` and returns a `ShardSummary`. `resample(local_indices, incoming_transfers)` calls `state.scatter_particles` then `simulator.synchronise_after_resample`. Also exposes `replay_step` (no inference, just propagate), `snapshot_*` (params, particle worlds, transfers), `metrics`, `shutdown`.
- **`WorkerHandle`** — a thin local wrapper around a `Shard` that mimics the Ray-actor handle interface (`send_step`, `collect_summary`, `send_resample`, `snapshot_*`, `record_timeout`/`record_success`, `state_memory_bytes`). Lets the orchestrator treat local and remote workers uniformly.

### `inference/coordination.py`

- **Free functions** `aggregate_shard_summaries`, `compute_resampling_indices`, `partition_resampling_by_shard`, `_resolve_shard` — pure mappings from a list of `ShardSummary` to global indices and per-shard transfer plans. The "resampling coordinator" role from CONTEXT.md §3.2.
- **`StepOrchestrator`** — drives one SMC step across N `WorkerHandle`s:
  1. `send_step` to all alive workers,
  2. `_collect_summaries` (with timeout/health bookkeeping via `record_timeout`/`record_success`),
  3. `WeightAlgebra.aggregate_summaries` → ESS,
  4. if `should_resample`: `_execute_resampling` calls `compute_resampling_indices` → `partition_resampling_by_shard` → `_materialise_transfers` → fans out `send_resample`,
  5. returns `StepMetrics`. Raises `AllParticlesInvalidError` if every shard has zero valid particles.

### `inference/runtime.py`

- **`InferenceRuntime`** (ABC) — lifecycle: `initialise(config, scene, simulator_factory, shard_state_factory, measurement_model)`, `execute_step`, `replay_step`, `snapshot_params`, `snapshot_particle_worlds`, `shutdown`.
- **`LocalInferenceRuntime`** — single-process implementation. Builds `WorkerHandle`s via `_create_local_worker_handle` (each wraps a freshly-instantiated `Shard`) and a `StepOrchestrator`. Used when `ExecutionBackend.LOCAL`.

### `infrastructure/ray_inference.py` — `RayInferenceRuntime`

Distributed implementation of `InferenceRuntime`. Lazily defines two Ray actor classes via `_get_ray_shard_worker_actor()` (wraps `Shard`) and `_get_ray_coordinator_actor()` (wraps `StepOrchestrator`). `initialise` spawns one shard actor per shard plus one coordinator actor; `execute_step` delegates to the coordinator. Memory snapshotting via `_read_cuda_memory_snapshot`, `_log_memory_summary`, `_state_allocated_bytes`. Same external contract as `LocalInferenceRuntime`, so callers don't change.

### `inference/session.py` — `InferenceSession`

The top-level façade `main.py` talks to. ~650 lines; data flow:

- `__init__` stores `SceneConfig`, `InferenceConfig`, factories, robot, target-pose provider, measurement model (default `GaussianWrenchLikelihood`).
- `run()` / `run_from_sensor_trigger(trajectory)` —
  - `_create_runtime()` picks `LocalInferenceRuntime` or `RayInferenceRuntime`,
  - `_sample_initial_params` draws from `_resolve_prior_bounds`,
  - `runtime.initialise(...)` builds workers,
  - per step: `_get_step_sample` (or `_get_replay_sample`) → `_sample_robot_step` (drives the real `BaseRobot`: target pose via `_get_target_pose`, IK via `franka_solve`, `_resolve_robot_command`, `_move_robot_joints`, `robot.get_sensor_reads`) → `runtime.execute_step` → `_execute_inference_sample`.
  - `_execute_inference_sample` updates `ConvergenceMonitor`, records `StepMetrics`, optionally calls `_record_particle_worlds_for_step` (cadence via `_should_record_particle_worlds`).
- `replay(trajectory)` — predict-only mode, no likelihood / resampling.
- `step()` — single-step driver.
- Read-only views: `posterior`, `posterior_mean_history`, `initial_particle_values`, `particle_history`, `particle_world_history`, `step_metrics_history`, `health`.
- `shutdown()` tears down the runtime + observability.
- Helpers: `_log_estimation_values`, `_build_result`, `_aggregate_timing`.

### `inference/__init__.py`

Re-exports the public surface from `config`, plus a lazy `__getattr__` for `InferenceSession`, `ShardState`, etc., so `simulation.warp_shard_state` can `from simbay.inference import ShardState` without import cycles.

---

## 7. Real-Robot & Trajectory Side

### `robots.py`

- **`BaseRobot`** (ABC) — `move_joints`, `get_pos`, `get_sensor_reads`, `wait_seconds`, `dt`.
- **`MujocoRobot`** — wraps `mujoco.MjModel/MjData/viewer` for the real-side rollout (the "ground truth" that produces measured wrench `zₜ`).
- **`RealRobot`** — ROS-backed stub for hardware deployment; same interface.

### `kinematics.py`

- **`IKProblem`** (ABC) — generic IK contract: `get_s`, `get_e`, `get_jacobian`, `step`, `clamp_to_limits`.
- **`StepMethods`** — static numerical step rules: `jacobian_transpose`, `pseudoinverse`, `DLS`, `SDLS` (the default).
- **`solve_IKProblem(problem, theta, t, ...)`** — generic loop.
- **`MujocoPoseIK`** — concrete 6-DOF pose IK against an MJCF site.

### `planning.py`

- `plan_linear_trajectory(start, target, vmax, dt, settle_time)` — straight-line cartesian path with settle.
- `_get_franka_solver()` — module-level cached `MujocoPoseIK`.
- `franka_solve(joints, target_pose, ...)` / `franka_pose(joints)` — wrappers used by `InferenceSession` and `main.py`.

---

## 8. Shared Utilities

- **`mujoco_utils.py`** — `load_mujoco_model`, `modify_object_properties` (apply `DEFAULT_OBJECT_PROPS` to a body), `prepare_model_for_warp`, `load_mujoco_particle_world` (rebuilds an MJCF world from a `ParticleWorldSnapshot` for offline replay), `_state_signature`.
- **`observability.py`** — OpenTelemetry traces (`setup_tracing`, `trace_method`, `trace_public_methods`, `span`, `traced_timing`, `annotate`), Prometheus metrics (`record_inference_step`, `set_run_metadata`, `set_memory_metrics`, `set_warp_memory`, `set_system_metrics`, `start_metrics_server`), system probes (`_collect_system_metrics`, `_read_gpu_metrics`), `weighted_quantile`. Module-level singletons; every other module imports decorators from here.
- **`logger.py`** — `JsonFormatter`, `DynamicStdoutHandler`, structured emitters `log_online_inference_step`, `log_online_inference_result`, `log_scalar_session_outcomes`. Used by `InferenceSession` and `main.py` to write run-level JSON lines.
- **`settings.py`** — env-var dataclass-style module: `SB_DEBUG`, `SB_PARTICLES`, `SB_SIMULATOR`, `SB_HEADLESS`, `FRANKA_HOME_QPOS`, `DEFAULT_OBJECT_PROPS`, `OTEL_ENDPOINT`, `APPLICATION_TRACER_NAME`.
- **`plots.py`** — `save_mass_estimate_history_plot` and helpers (`_style_legend`, `_set_panel_title`, `_add_stat_block`). Called from `main.py` after a run.

---

## 9. End-to-End Data Flow (Single Step)

```
[main.py]
  SceneConfig, InferenceConfig
       │
       ▼
[InferenceSession.run_from_sensor_trigger]
  ├─► _create_runtime() ──► LocalInferenceRuntime | RayInferenceRuntime
  │       └─► Shard × N (each owns ShardState + Simulator)
  │       └─► StepOrchestrator
  ├─► loop per step:
  │     _sample_robot_step(step_id):
  │         target_pose ← TargetPoseProvider | trajectory[step_id]
  │         joints      ← franka_solve(current_joints, target_pose)
  │         MujocoRobot.move_joints(joints)
  │         control_input, zₜ ← robot.get_pos / robot.get_sensor_reads
  │     runtime.execute_step(step_id, control_input, zₜ):
  │         StepOrchestrator.execute_step:
  │           for each WorkerHandle: send_step → Shard.step
  │             Shard.step → propagate → validate → GaussianWrenchLikelihood → summarise
  │             returns ShardSummary
  │           WeightAlgebra.aggregate_summaries → (weights, ess)
  │           if should_resample:
  │             compute_resampling_indices (systematic_resample)
  │             partition_resampling_by_shard
  │             snapshot_particle_transfer per shard → ParticleTransfer payloads
  │             send_resample(local_idx, incoming) → Shard.resample
  │               ShardState.scatter_particles
  │               Simulator.synchronise_after_resample (Warp gather/scatter or MuJoCo deepcopy)
  │           returns StepMetrics
  │     ConvergenceMonitor.update(posterior_var, resampled) → ConvergenceStatus
  │     observability.record_inference_step(...)
  │     logger.log_online_inference_step(...)
  └─► _build_result + plots.save_mass_estimate_history_plot
```

---

## 10. Key Invariants

- **Layer rule.** `pf.py` and `physics.py` ABCs never import from `inference/` or `simulation/*`. `inference/*` never imports from `simulation/*` (factories are injected from `main.py`).
- **SoA everywhere.** Particle state is per-field arrays indexed by particle id (`physics.ShardState`).
- **Mask-before-likelihood.** `propagate` → `validate` → mask → `evaluate` is enforced in `physics.run_step` and mirrored in `Shard.step`.
- **Resampling never mutates weights directly.** The orchestrator computes indices + transfers; only `Shard.resample` (via `ShardState.scatter_particles` + `Simulator.synchronise_after_resample`) touches state.
- **Runtime polymorphism.** `LocalInferenceRuntime` and `RayInferenceRuntime` share the `InferenceRuntime` ABC; `WorkerHandle` mirrors the Ray actor handle interface so `StepOrchestrator` is backend-agnostic.
