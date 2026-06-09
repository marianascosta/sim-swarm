# PySimbay Architecture

PySimbay is a GPU-accelerated particle-filter library for Simbay. Its core
contract is MuJoCo-native: callers provide MuJoCo-compatible state, control, and
observation data, while PySimbay owns particle bookkeeping, batched MuJoCo Warp
simulation, optional Ray sharding, and telemetry.

The library is organized around one estimation loop:

1. Maintain a weighted particle cloud.
2. Write each particle into a batched MuJoCo Warp world.
3. Advance all worlds with the same control input.
4. Compare simulated sensor state with a real observation.
5. Normalize weights, resample when effective sample size is low, and expose an
   estimate plus metrics.

## Module Map

`pysimbay.__init__`
: Public package facade. Re-exports builders, Warp strategies, telemetry helpers,
  observation event helpers, and plotting utilities.

`pysimbay.warp_particle_filter`
: Factory and distributed execution layer. `build_warp_particle_filter(...)`
  builds a local `ParticleFilterRegularized`. `build_ray_warp_particle_filter(...)`
  builds a `RayWarpParticleFilter` facade backed by a Ray controller actor and
  shard actors.

`pysimbay.estimation.particle_filter`
: Local particle-filter algorithm. `ParticleFilterRegularized` owns particles,
  weights, history, ESS-based regularized resampling, state estimates, and
  per-step metric snapshots. It delegates motion and measurement logic to
  strategy interfaces.

`pysimbay.estimation.motion`
: Motion strategy interface. `BaseMotionModel` defines `propagate(...)` and
  `change_internal_state(...)`.

`pysimbay.estimation.measurement`
: Measurement strategy interface. `BaseMeasurementModel` defines
  `compute_likelihoods(...)`.

`pysimbay.warp_container`
: Batched simulation container. `WarpRobotContainer` creates one
  `MujocoWarpRobot` with `nworld == num_particles` and exposes host MuJoCo model
  and data plus Warp model and data.

`pysimbay.robots.warp_mujoco_robot`
: MuJoCo Warp robot adapter. `MujocoWarpRobot` mirrors one selected world back to
  host MuJoCo data when users request joint, end-effector, force, or torque reads,
  while simulation steps run through MuJoCo Warp.

`pysimbay.warp_motion`
: Warp-backed motion strategy. `WarpPositionMotionModel` writes particle states
  into batched `qpos`, broadcasts real robot arm state into every world, steps the
  Warp simulation, and syncs selected state back to host when needed.

`pysimbay.warp_measurement`
: Warp-backed measurement strategy. `WarpBinaryContactMeasurementModel` computes
  per-world binary contact likelihoods from torque-sensor norms on the device and
  returns one likelihood per particle.

`pysimbay.observation`
: Control and observation event contract. `ObservationEvent`,
  `ObservationSource`, and `LatestEventMailbox` support remote-controller style
  integrations where the latest observation matters more than preserving every
  queued event.

`pysimbay.metrics`
: Prometheus metrics and per-step snapshots. `StepMetricSnapshot`,
  `build_step_snapshot(...)`, `record_step_metrics(...)`, and
  `start_metrics_server(...)` turn filter runtime state into scrapeable gauges.

`pysimbay.tracing`
: OpenTelemetry integration. `setup_tracing()` configures Ray worker tracing,
  while decorators and helper spans preserve trace context across controller and
  actor calls.

`pysimbay.benchmark_plots`
: Scaling benchmark CSV loader and plotting utility exposed as
  `plot_scaling_benchmarks(...)`.

## Architectural Layers

The package has four layers.

Public facade
: `pysimbay.__init__` is the stable import surface. Most users should build
  filters through `build_warp_particle_filter(...)` or
  `build_ray_warp_particle_filter(...)` and should not instantiate internal Ray
  actors directly.

Estimation core
: `ParticleFilterRegularized` implements generic particle-filter control flow.
  It does not know MuJoCo Warp details except through its motion and measurement
  strategies.

Simulation strategies
: `WarpPositionMotionModel` and `WarpBinaryContactMeasurementModel` translate
  the generic estimation operations into batched MuJoCo Warp state writes,
  physics steps, and sensor likelihood calculations.

Execution and observability
: The local path runs the core filter in-process. The Ray path shards particles
  across actors and keeps the same user-facing operations. Metrics and tracing
  instrument both paths.

## Local Particle-Filter Dataflow

Construction:

1. Caller invokes `build_warp_particle_filter(...)` with particle count, state
   limits, object properties, timestep, ESS threshold, and optional Warp/MuJoCo
   sizing options.
2. The builder creates a `WarpRobotContainer` with one batched `MujocoWarpRobot`.
3. The builder creates `WarpPositionMotionModel` and
   `WarpBinaryContactMeasurementModel` against that container.
4. The builder creates `ParticleFilterRegularized` with the strategy objects and
   state bounds.

Step:

1. Caller passes `control_input`, `observation`, and `current_state` to
   `ParticleFilterRegularized.step(...)`.
2. `predict(...)` delegates to `WarpPositionMotionModel.propagate(...)`.
3. The motion model writes each particle into a Warp world, broadcasts real robot
   state from `current_state`, applies control, and advances MuJoCo Warp.
4. `update(...)` delegates to
   `WarpBinaryContactMeasurementModel.compute_likelihoods(...)`.
5. The measurement model reads batched torque sensor data, thresholds simulated
   contact, and returns one likelihood per particle.
6. The filter applies likelihoods to weights, handles extinction resets, and
   normalizes weights.
7. `resample(...)` computes effective sample size and runs regularized
   resampling when ESS falls below `N * ess_threshold_ratio`.
8. The filter records state history, builds a `StepMetricSnapshot`, and exports
   Prometheus gauges.

Readback:

1. `estimate()` returns the weighted mean particle state unless a custom
   estimator is supplied.
2. `get_history()` returns recorded particles, weights, and estimates.
3. Robot sensor and state read methods call `sync_host()` before returning host
   MuJoCo data for the selected world.

## Ray-Sharded Dataflow

Construction:

1. Caller invokes `build_ray_warp_particle_filter(...)`.
2. The builder computes `K = ceil(num_particles / particles_per_actor)`.
3. Ray runtime environment setup propagates the local `pysimbay` package and
   tracing environment.
4. A Ray controller actor owns global weights, global particles, step metrics,
   and the facade-level filter state.
5. K particle actors each own one local `ParticleFilterRegularized` shard backed
   by its own `WarpRobotContainer`.

Step:

1. Caller invokes `RayWarpParticleFilter.step(...)`.
2. The facade forwards the request to the controller actor with optional trace
   context.
3. The controller asks shard actors to predict and compute local likelihoods.
4. The controller concatenates likelihoods, updates global weights, performs
   global resampling decisions, and pushes resampled particle slices back to
   shard actors.
5. The controller builds aggregate metrics using shard size, actor count, GPU
   allocation, sync counts, and global particle/weight arrays.
6. The facade returns lightweight control to the caller. Large arrays return only
   through `snapshot(...)` or history requests.

Lifecycle:

1. `begin_trace(...)` starts a controller-owned root trace for a long-running
   sweep.
2. `snapshot(include_history=False)` returns current distributed filter state.
3. `reset(...)` resets controller and shard state.
4. `close(...)` releases Ray resources owned by the facade/controller.

## Observation Event Dataflow

Remote-control integrations can feed the filter through `ObservationEvent`.

1. A controller or sensor source creates an event with `control`, `observation`,
   optional `current_state`, sequence number, timestamp, and source label.
2. `LatestEventMailbox.put(...)` stores the newest event.
3. If the existing and incoming events share the same sequence, their control
   dictionaries are merged with `additive_control_merge(...)`.
4. The filter loop calls `pop()` to consume the latest event and drops older
   replaced state.

This mailbox is intentionally a one-slot contract. It is useful for live control
loops where stale observations should not build an unbounded queue.

## Telemetry Dataflow

Metrics:

1. The owner process calls `start_metrics_server(...)` once.
2. Each local or Ray step builds a `StepMetricSnapshot`.
3. `record_step_metrics(...)` updates Prometheus gauges with timing, throughput,
   ESS, weight quality, memory, sync, error, and deadline data.
4. Benchmark scripts can persist the same fields to CSV and use
   `plot_scaling_benchmarks(...)` to create scaling plots.

Tracing:

1. Driver and Ray workers call `setup_tracing()` through normal startup or Ray's
   `pysimbay.tracing:setup_tracing` hook.
2. Public filter methods and controller/actor phases attach spans around predict,
   likelihood, resample, snapshot, and sweep-cycle work.
3. Environment variables select OTLP endpoint and protocol for local and Ray
   worker exports.

## Primary Use Cases

Local object pose estimation
: A caller estimates object `x, y` or `x, y, theta` with a single in-process
  `ParticleFilterRegularized`. This is the simplest path for development,
  deterministic checks, and small particle counts.

GPU-batched contact filtering
: A caller uses one MuJoCo Warp container to evaluate contact likelihoods for
  many particles without N independent CPU robot reads.

Ray-distributed particle filtering
: A caller scales particle count by sharding particles across Ray actors. This is
  intended for benchmark runs, deadline experiments, and larger sweeps where
  copying all world state to the driver on every step would dominate runtime.

Live controller integration
: A controller emits latest observation/control events into `LatestEventMailbox`.
  The filter loop consumes only the freshest event and merges repeated sequence
  controls.

Scaling and deadline analysis
: A benchmark driver records `StepMetricSnapshot` fields, Prometheus scrapes live
  runs, and `plot_scaling_benchmarks(...)` produces latency, throughput, memory,
  deadline, shard-size, and GPU-fraction plots.

## Design Constraints

- The public API should remain MuJoCo-native: callers may inspect `model`, `data`,
  `warp_model`, and `warp_data` when they need low-level control.
- The estimation core should stay strategy-based so new motion or measurement
  models can be introduced without rewriting particle-filter control flow.
- The local and Ray facades should preserve the same high-level verbs:
  `step`, `predict`, `update`, `resample`, `estimate`, `snapshot`, `reset`, and
  `close` where applicable.
- The Ray path should avoid implicit high-volume array transfer to the driver.
  Full particle and history transfer should remain explicit through snapshots.
- Metrics and tracing should not change filter semantics. They should be safe to
  enable for both local debugging and distributed runs.
