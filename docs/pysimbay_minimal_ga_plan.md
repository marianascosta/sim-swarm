# PySimbay GA Implementation Plan

PySimbay should provide a production-ready public API for robotics researchers.
Researchers describe the estimation problem. PySimbay owns execution selection,
MuJoCo backend selection, distributed setup, simulation wiring, telemetry, and
validation.

## 1. Public Entry Point

Implement one normal user-facing builder:

```python
build_particle_filter(...)
```

Example usage:

```python
from pysimbay import build_particle_filter

particle_filter = build_particle_filter(
    num_particles=NUM_PARTICLES,
    limits=limits,
    object_props=DEFAULT_OBJECT_PROPS,
    dt=robot.dt,
    ess_threshold=0.5,
    execution="auto",
    object_body_name="object",
    torque_sensor_name="hand_torque",
)
```

`build_particle_filter(...)` returns a filter object with:

- `step(control_input, observation, current_state)`
- `predict(control_input)`
- `update(observation)`
- `resample(current_state)`
- `estimate()`
- `reset(state)`
- `update_internal_state(state)`
- `get_history()`
- `snapshot(...)` when distributed execution supports it
- `close()` when the selected execution mode owns external resources

## 2. Public Names

Use behavior-focused public names:

- `ParticleFilter`: local filter object.
- `DistributedParticleFilter`: distributed filter facade.
- `FilterInput`: one control, observation, and optional current-state sample for
  one filter step.
- `LatestInput`: one-slot latest-input holder.
- `PositionMotionModel`: backend-neutral position/pose motion model.
- `ContactMeasurementModel`: backend-neutral contact measurement model.
- `MassMotionModel`: backend-neutral object-mass motion model.
- `MassMeasurementModel`: backend-neutral mass/force measurement model.
- `MujocoSimulation`: common MuJoCo simulation backend interface.
- `MujocoWarpSimulation`: MuJoCo Warp backend adapter.
- `MujocoCpuSimulation`: CPU MuJoCo backend adapter.

Keep compatibility aliases where needed during migration.

## 3. Runtime Environment

Read runtime and infrastructure settings from `PYSIMBAY_*` environment variables.

Environment variables:

- `PYSIMBAY_EXECUTION`: default execution mode. Values: `auto`, `local`,
  `distributed`.
- `PYSIMBAY_RAY_ADDRESS`: distributed execution address.
- `PYSIMBAY_PARTICLES_PER_ACTOR`: distributed shard size.
- `PYSIMBAY_NUM_GPUS_PER_ACTOR`: GPU fraction per distributed actor.
- `PYSIMBAY_NUM_CPUS_PER_ACTOR`: CPU allocation per distributed actor.
- `PYSIMBAY_MUJOCO_BACKEND`: MuJoCo backend. Values: `warp`, `cpu`.
- `PYSIMBAY_DEVICE`: compute device for the Warp backend, for example `cuda:0`.
- `PYSIMBAY_PROMETHEUS_SERVER_IP`: metrics bind address.
- `PYSIMBAY_PROMETHEUS_SERVER_PORT`: metrics bind port.
- `PYSIMBAY_CONTROL_DEADLINE_MS`: control-loop deadline.
- `PYSIMBAY_OTLP_ENDPOINT`: tracing endpoint.
- `PYSIMBAY_OTLP_PROTOCOL`: tracing protocol.

Execution behavior:

- `execution="auto"` uses distributed execution when `PYSIMBAY_RAY_ADDRESS` is
  set.
- `execution="auto"` uses local execution when `PYSIMBAY_RAY_ADDRESS` is absent.
- `execution="distributed"` validates `PYSIMBAY_RAY_ADDRESS` before creating the
  filter.
- Telemetry uses documented defaults when optional telemetry variables are
  absent.

## 4. MuJoCo Backend Interface

Add `src/pysimbay/simulation.py` with a small `MujocoSimulation` interface.

Required behavior:

- create `num_particles` simulation worlds
- write particle object state into worlds
- write object mass or other supported object parameters into worlds
- write real robot `qpos`, `qvel`, and control into worlds
- step the simulation
- read force and torque sensor batches
- expose host MuJoCo `model` and `data` when needed
- report host-sync metrics when available

Implement adapters:

- `MujocoWarpSimulation`: wraps current MuJoCo Warp behavior.
- `MujocoCpuSimulation`: wraps CPU MuJoCo behavior.

Backend selection comes from `PYSIMBAY_MUJOCO_BACKEND`.

## 5. Backend-Neutral Models

Motion and measurement modules depend on `MujocoSimulation`.

Layering:

```text
public API
  -> estimator assembly
    -> backend-neutral motion and measurement
      -> MujocoSimulation
        -> MujocoWarpSimulation
        -> MujocoCpuSimulation
```

Default pose/contact models:

- `PositionMotionModel`
- `ContactMeasurementModel`

Mass-estimation models:

- `MassMotionModel`
- `MassMeasurementModel`

`PositionMotionModel` handles object position or planar pose state.
`ContactMeasurementModel` handles torque/force contact evidence.
`MassMotionModel` writes particle mass values into the simulation backend.
`MassMeasurementModel` computes likelihoods from force or torque evidence.

## 6. Robotics Arguments

Expose robotics names as public builder arguments:

```python
object_body_name="object"
force_sensor_name="hand_force"
torque_sensor_name="hand_torque"
ee_site_name="pinch_site"
```

Thread these into `MujocoSimulation`, motion models, and measurement models.

## 7. Custom Models

Allow direct custom model injection:

```python
motion_model=None
measurement_model=None
```

Default behavior:

```python
if motion_model is None:
    motion_model = PositionMotionModel(...)

if measurement_model is None:
    measurement_model = ContactMeasurementModel(...)
```

Mass-estimation usage can select mass models:

```python
particle_filter = build_particle_filter(
    num_particles=NUM_PARTICLES,
    limits=mass_limits,
    object_props=DEFAULT_OBJECT_PROPS,
    dt=robot.dt,
    ess_threshold=0.5,
    motion_model=MassMotionModel(...),
    measurement_model=MassMeasurementModel(...),
)
```

## 8. Distributed Execution

`build_particle_filter(...)` translates `execution` and `PYSIMBAY_*` settings into
local or distributed internals.

Distributed behavior:

- shard by `PYSIMBAY_PARTICLES_PER_ACTOR`
- perform global resampling
- push resampled particle slices back to workers
- transfer snapshots and history only through explicit calls
- release owned resources in `close()`
- report shard, GPU, timing, ESS, memory, and throughput metrics

## 9. Latest Input

`LatestInput` is a one-slot latest-input holder.

Behavior:

```text
put(input) replaces the pending input.
pop() returns and clears the pending input.
```

Methods:

- `put(input)`
- `pop()`
- `peek()` when callers need read-without-clear behavior
- `clear()` when callers need explicit reset behavior

`put(input)` increments the input-event metric.

## 10. Telemetry

Preserve telemetry as a public contract:

- `StepMetricSnapshot.as_dict()`
- `record_step_metrics(...)`
- `start_metrics_server(...)`
- `setup_tracing()`
- `pysimbay_` metric prefix

Telemetry records runtime behavior and leaves filter estimates unchanged.

## 11. Plotting

Keep `plot_scaling_benchmarks(...)` as an offline public function for benchmark
CSV files and saved plots.

## 12. Demo

Create a new demo file:

```text
demo/mass_estimation.py
```

The demo should show mass estimation through the public API:

- import `build_particle_filter`
- configure mass bounds
- select `MassMotionModel` and `MassMeasurementModel`
- use `PYSIMBAY_MUJOCO_BACKEND` for backend selection
- use `PYSIMBAY_*` environment variables for runtime settings
- run a short local simulation path by default
- print the estimated mass
- keep the script executable as `python demo/mass_estimation.py`

## 13. Client Usage

Normal client scripts use one public call:

```python
particle_filter = build_particle_filter(
    num_particles=NUM_PARTICLES,
    limits=limits,
    object_props=DEFAULT_OBJECT_PROPS,
    dt=robot.dt,
    ess_threshold=ESS_THRESHOLD,
    execution="auto",
    object_body_name="object",
    torque_sensor_name="hand_torque",
)
```

Runtime setup uses environment variables:

```bash
export PYSIMBAY_EXECUTION=auto
export PYSIMBAY_RAY_ADDRESS=ray://10.10.3.15:10001
export PYSIMBAY_MUJOCO_BACKEND=warp
export PYSIMBAY_DEVICE=cuda:0
export PYSIMBAY_PARTICLES_PER_ACTOR=500
export PYSIMBAY_NUM_GPUS_PER_ACTOR=0.25
```

## 14. Comments

Keep comments that explain:

- MuJoCo address layout
- quaternion layout
- backend behavior
- distributed lifecycle behavior
- physics assumptions
- non-obvious performance constraints

## 15. Tests

Add focused tests for:

- public builder passes object and sensor names through
- public builder uses default backend-neutral motion and measurement models
- public builder accepts custom backend-neutral motion and measurement models
- `execution="local"` calls local internals
- `execution="distributed"` calls distributed internals
- `execution="auto"` chooses distributed when `PYSIMBAY_RAY_ADDRESS` is present
- `execution="auto"` chooses local when `PYSIMBAY_RAY_ADDRESS` is absent
- distributed runtime settings are read from `PYSIMBAY_*`
- backend selection is read from `PYSIMBAY_MUJOCO_BACKEND`
- `PositionMotionModel` works with a fake simulation backend
- `ContactMeasurementModel` works with a fake simulation backend
- `MassMotionModel` works with a fake simulation backend
- `MassMeasurementModel` works with a fake simulation backend
- `LatestInput` keeps only the latest input
- invalid execution and backend settings fail clearly

Use fakes for unit tests. GPU, Ray, and full MuJoCo integration checks can live in
separate integration coverage.

## 16. Docs

Update:

- `README.md`
- `docs/public_api_requirements.md`
- `docs/public_api_class_diagram.mmd`
- `docs/usage_expectations_public_api.md`

Docs should show the normal public path:

```python
from pysimbay import build_particle_filter

particle_filter = build_particle_filter(...)
```

## Done When

- Normal users call `build_particle_filter(...)`.
- Public names describe behavior.
- Client code uses `PYSIMBAY_*` for runtime and infrastructure settings.
- Researchers can choose `PYSIMBAY_MUJOCO_BACKEND=warp` or
  `PYSIMBAY_MUJOCO_BACKEND=cpu`.
- CPU MuJoCo and MuJoCo Warp run behind `MujocoSimulation`.
- Default motion and measurement model names are backend-neutral.
- `LatestInput` is a one-slot latest-input holder.
- `demo/mass_estimation.py` demonstrates mass estimation through the public API.
- Existing callers have compatibility aliases or a documented migration.
- Tests cover public builder behavior, environment settings, backend selection,
  latest-input behavior, telemetry contract, mass-estimation models, and `uv`
  package setup.

## 17. Package Management With uv

Use `uv` for PySimbay development, demos, and runtime dependency management.

Add or update the PySimbay package metadata so `uv` can install the package and
all runtime dependencies directly from `pyproject.toml`.

Dependency alignment source:

- Keep PySimbay dependencies aligned with `../pyproject.toml`.
- Include the dependencies needed by the parent Simbay runtime and demos.
- Keep dependency versions compatible with Python `>=3.12`.

Runtime dependencies to include or verify:

- `numpy`
- `matplotlib`
- `mujoco >=3.8.1,<4.0.0`
- `mujoco-warp >=3.8.1,<4.0.0`
- `open3d >=0.19.0,<0.20.0`
- `ray[client] >=2.55.1,<3.0.0`
- `opentelemetry-api`
- `opentelemetry-sdk`
- `opentelemetry-exporter-otlp-proto-grpc`
- `opentelemetry-exporter-otlp-proto-http`
- `opentelemetry-proto >=1.27,<2.0`
- `prometheus-client`

Development dependencies to include or verify:

- `ray[default] >=2.55.1,<3.0.0`
- `py-spy >=0.4.2,<0.5.0`
- test tooling used by the package

Expected commands:

```bash
uv sync
uv run python demo/mass_estimation.py
uv run python -m pytest
```

`demo/mass_estimation.py` should run through `uv run` using the package
environment.

Docs should show `uv` commands for installation, demo execution, and tests.

