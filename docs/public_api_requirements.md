# Public API Requirements

This document records the expected public API contract for PySimbay. It is a
requirements document for users and maintainers, not a complete reference for
private implementation details.

## Public Import Surface

The top-level `pysimbay` package should expose the stable user-facing API:

- `ParticleFilter`
- `build_particle_filter`
- `build_warp_particle_filter`
- `build_ray_warp_particle_filter`
- `RayWarpParticleFilter`
- `WarpRobotContainer`
- `WarpPositionMotionModel`
- `WarpBinaryContactMeasurementModel`
- `StepMetricSnapshot`
- `record_step_metrics`
- `start_metrics_server`
- `setup_tracing`
- `plot_scaling_benchmarks`
- `ObservationEvent`
- `ObservationSource`
- `LatestEventMailbox`
- `additive_control_merge`

Everything named with a leading underscore, including Ray controller and shard
actor classes, is internal unless promoted in this document.

## Public Filter Requirements

`ParticleFilter(...)` must:

- Construct the public particle-filter facade from particle count, state limits,
  object properties, timestep, MuJoCo model path, strategy objects or strategy
  classes, ESS threshold, backend selection, execution selection, and Warp/Ray
  sizing options.
- Internally select the local `ParticleFilterRegularized` implementation for
  local execution and the Ray-backed distributed facade for distributed
  execution. Users should not need to import builder functions to switch
  execution mode.
- Provide `step`, `predict`, `update`, `resample`, `record_state`, `estimate`,
  `reset`, `update_internal_state`, and `get_history`.
- Record one post-step history sample after each successful `step()` call.
- Return history as plain Python dictionaries of NumPy arrays so callers can
  plot estimates without depending on private implementation classes.
- Keep MuJoCo-native `container` and `simulation` access available for advanced
  local callers.
- Route supported mass model interfaces to the internal distributed mass
  implementation when distributed execution is selected.
- Reject distributed execution clearly when callers provide custom motion or
  measurement models that no internal distributed implementation can run yet.

`build_particle_filter(...)` must remain a keyword-compatible wrapper returning
`ParticleFilter` for existing call sites.

## Builder Requirements

`build_warp_particle_filter(...)` must:

- Create a local `ParticleFilterRegularized`.
- Accept particle count, state limits, object properties, timestep, ESS
  threshold, device selection, and MuJoCo Warp sizing options.
- Construct the `WarpRobotContainer`, `WarpPositionMotionModel`, and
  `WarpBinaryContactMeasurementModel` needed by the filter.
- Return a filter that supports `step`, `predict`, `update`, `resample`,
  `estimate`, `reset`, `update_internal_state`, and `get_history`.
- Avoid requiring callers to instantiate MuJoCo Warp strategy objects manually
  for the default contact-filter use case.

`build_ray_warp_particle_filter(...)` must:

- Create a `RayWarpParticleFilter` facade with the same high-level filtering
  operations as the local path.
- Shard particles by `particles_per_actor`.
- Accept Ray address, runtime environment, CPU/GPU actor allocation, local
  working directory, and trace-context options.
- Keep high-volume particle and history arrays remote unless the caller
  explicitly asks for a snapshot or history.
- Own or reuse a Ray connection according to the builder's Ray initialization
  behavior and release owned resources through `close()`.

## Particle Filter Requirements

`ParticleFilterRegularized` must:

- Store particles as an `(N, dim)` NumPy array and weights as a length-`N` NumPy
  array.
- Initialize particles uniformly within `state_bounds`.
- Delegate prediction to `BaseMotionModel.propagate(...)`.
- Delegate likelihood calculation to
  `BaseMeasurementModel.compute_likelihoods(...)`.
- Normalize weights after applying likelihoods.
- Detect particle extinction when all weights collapse or become invalid and
  reset weights to a uniform distribution.
- Resample when effective sample size falls below
  `num_particles * ess_threshold_ratio`.
- Clip particles back into configured bounds after resampling.
- Allow optional `bound_enforcer` and `mean_estimator` hooks.
- Record per-step history and expose it through `get_history()`.
- Build and record a `StepMetricSnapshot` after each successful or failed step.
- Increment an error count when a step fails and then re-raise the exception.

## Strategy Interface Requirements

`BaseMotionModel` must define:

- `propagate(particles, control_input) -> np.ndarray`
- `change_internal_state(particles, real_state) -> None`

`BaseMeasurementModel` must define:

- `compute_likelihoods(particles, observation) -> np.ndarray`

Implementations must return arrays aligned with the incoming particle order.

## Warp Container Requirements

`WarpRobotContainer` must:

- Represent `num_particles` independent simulation worlds through one
  `MujocoWarpRobot`.
- Expose host MuJoCo `model` and `data`.
- Expose MuJoCo Warp `warp_model` and `warp_data`.
- Expose `num_particles`, object properties, timestep, device, and configured
  MuJoCo Warp sizing values.
- Provide host-sync metric consumption through the underlying robot.
- Treat `robots` as a migration compatibility surface, not as the primary
  batched API.

## Warp Motion Requirements

`WarpPositionMotionModel` must:

- Support 2D particle states `(x, y)` and 3D particle states `(x, y, theta)`.
- Write particle state into the selected object's MuJoCo `qpos` in each Warp
  world.
- Encode `theta` as a Z-axis quaternion for free-joint object state.
- Zero object velocity degrees of freedom before stepping.
- Broadcast real robot arm `qpos` and `qvel` from `current_state` into every
  world when available.
- Apply control input consistently across all particle worlds.
- Advance the batched MuJoCo Warp simulation.
- Update internal state from real state without forcing callers to touch Warp
  arrays directly.

## Warp Measurement Requirements

`WarpBinaryContactMeasurementModel` must:

- Look up a named torque sensor, defaulting to `hand_torque`.
- Compute a torque-norm threshold per world on the device.
- Compare simulated binary contact with `observation["contact"]`.
- Return one likelihood per particle as a NumPy array.
- Support separate penalties for false-positive and false-negative contact
  evidence through likelihood configuration.
- Raise clear configuration errors when the requested sensor does not exist or
  has invalid dimension.

## Ray Facade Requirements

`RayWarpParticleFilter` must:

- Provide `update_internal_state`, `begin_trace`, `predict`, `update`,
  `resample`, `step`, `estimate`, `snapshot`, `reset`, and `close` operations.
- Preserve trace context across facade, controller, and actor boundaries when
  tracing is enabled.
- Aggregate shard likelihoods and weights into one global filter state.
- Perform global resampling decisions rather than allowing shards to resample
  independently.
- Push resampled particle slices back to shard actors.
- Report aggregate metrics with shard count, shard size, max shard size,
  fractional GPU allocation, throughput, timing, ESS, and memory fields.
- Avoid exposing internal actor handles as the normal user API.

## Observation Requirements

`ObservationEvent` must carry:

- `control`
- `observation`
- optional `current_state`
- optional `sequence`
- optional `timestamp_s`
- optional `source`

`ObservationSource` must define:

- `next_event() -> ObservationEvent | None`

`LatestEventMailbox` must:

- Store one latest event.
- Drop stale replaced events.
- Merge controls for same-sequence events with its configured control merger.
- Expose `put`, `pop`, `peek`, and `clear`.

`additive_control_merge(...)` must:

- Add numeric values with matching keys.
- Let incoming nonnumeric values replace existing values.
- Preserve existing keys not present in the incoming control.

## Telemetry Requirements

`StepMetricSnapshot` must:

- Represent one completed or failed particle-filter step.
- Include particle count, dimension, backend, shard metadata, GPU allocation,
  timing, throughput, memory, ESS, entropy, resample/extinction flags, sync
  counts, error count, estimate mean, estimate standard deviation, and likelihood
  summary fields.
- Convert to plain Python data through `as_dict()`.

`start_metrics_server(...)` must:

- Start a Prometheus scrape endpoint.
- Respect environment defaults for bind address and port.
- Be safe to call from the process that owns the filter.

`record_step_metrics(...)` must:

- Publish the latest `StepMetricSnapshot` values to Prometheus gauges.
- Preserve the `pysimbay_` metric name prefix.

`setup_tracing()` must:

- Initialize OpenTelemetry for local and Ray worker execution.
- Respect PySimbay and standard OTLP environment variables.
- Be importable as Ray startup hook `pysimbay.tracing:setup_tracing`.

## Plotting Requirements

`plot_scaling_benchmarks(...)` must:

- Load scaling benchmark CSV output.
- Generate latency, throughput, memory, deadline, shard-size, and GPU-fraction
  plots in the requested output directory.
- Avoid requiring a live Ray or MuJoCo Warp runtime for offline plotting.

## Compatibility Requirements

- Public functions and compatibility builders should keep keyword-compatible
  signatures unless a versioned
  migration is documented.
- Public return types should stay NumPy/Python data structures rather than
  forcing callers to depend on private actor or Warp internals.
- MuJoCo-native access to model/data objects should remain available for advanced
  callers.
- Local and Ray execution paths should use the same names for equivalent
  operations and metrics.
- Runtime telemetry should be optional and should not change filter estimates.

## Documentation Requirements

- `README.md` should introduce the public import surface and link to detailed
  architecture and API requirements.
- `docs/public_api_class_diagram.mmd` should stay aligned with the public import
  surface.
- Any new public class, function, environment variable, or metric should update
  this requirements document.
