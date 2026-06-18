# pysimbay

Problem-agnostic particle-estimation runtime for simulation-backed inference.

Users define the inference problem with a `ProblemAdapter`, motion model, and
measurement model. `pysimbay` provides the reusable execution substrate:
robot interfaces, simulation backends, local particle filtering, Ray placement,
metrics, and tracing.

The project targets Python 3.10 (`requires-python = ">=3.10"`), matching the
Ray base Docker image, which ships only Python 3.10.

## Architecture

```mermaid
classDiagram
direction LR

class ParticleEstimation {
    <<Facade>>
    +run()
}

class run_estimation {
    <<composition root>>
}

class ParticleFilter {
    <<Protocol>>
    +step()
    +estimate()
    +metrics()
}

class ParticleFilterRegularized {
    <<Local>>
    +step()
}

class DistributedParticleFilter {
    <<Ray placement>>
    +step()
}

class ParticleFilterWorker {
    +predict()
    +compute_likelihoods()
    +set_state()
}

class Simulation {
    <<Protocol>>
    +apply_control()
    +step()
    +get_observation()
    +reorder_state()
}

class MujocoSimulation
class WarpSimulation

class BaseRobot {
    +apply_control()
    +read_observation()
    +get_state()
}

class ProblemAdapter {
    <<User-defined>>
    +bounds()
    +motion_model()
    +measurement_model()
}

class BaseMotionModel {
    +propagate()
    +sync_simulation()
}

class BaseMeasurementModel {
    +compute_likelihoods()
}

run_estimation ..> ParticleEstimation
ParticleEstimation o-- ParticleFilter
ParticleFilter <|.. ParticleFilterRegularized
ParticleFilter <|.. DistributedParticleFilter
ParticleFilterRegularized *-- ParticleFilterWorker
DistributedParticleFilter *-- ParticleFilterWorker
ParticleFilterWorker o-- Simulation
Simulation <|.. MujocoSimulation
Simulation <|.. WarpSimulation
Simulation o-- BaseRobot
ParticleFilterWorker o-- BaseMotionModel
ParticleFilterWorker o-- BaseMeasurementModel
ParticleFilterWorker o-- ProblemAdapter
```


## Install And Run The Demo

Install `uv`, create a Python 3.10 environment, and install this package in
editable mode. Add the optional extras you need (`distributed` for the Ray
backend, `plotting` for the demo plots):

```bash
uv venv --python 3.10
uv pip install -e '.[distributed,plotting]'
```

Run the mass-estimation demo:

```bash
PYTHONPATH=src uv run python demo/demo_mass.py
```

The demo imports `MassProblem` from `pysimbay.examples.mass` and passes it to
`run_estimation(...)`. Problem-specific classes are examples, not core runtime
backends.

## Public API

- `run_estimation(scene=..., backend=..., trajectory=..., problem=..., robot=...)`:
  composition root for complete estimation runs.
- `build_filter(scene=..., backend=..., problem=...)`: construct a local or
  distributed `ParticleFilter` without running it.
- `ParticleEstimation`: public facade that runs a `ParticleFilter` over a
  trajectory.
- `ParticleFilterRegularized`: local in-process implementation.
- `DistributedParticleFilter`: Ray placement strategy using generic workers.
- `ParticleFilterWorker`: problem-agnostic execution unit for one shard.
- `Simulation`, `MujocoSimulation`, `WarpSimulation`: backend contracts and
  implementations.
- `BaseRobot`, `MujocoRobot`, `MujocoWarpRobot`, `RealRobot`: robot interface
  layer.
- `ProblemAdapter`, `BaseMotionModel`, `BaseMeasurementModel`: user-defined
  inference interfaces.
- `ObservationEvent`, `ObservationSource`, `LatestEventMailbox`: event contract
  and one-slot merge mailbox for remote-controller integrations.
- `start_metrics_server(...)`: start a Prometheus scrape endpoint for per-step
  particle-filter metrics.
- `setup_tracing()`: Ray tracing startup hook for PySimbay method spans.

Default distributed shard sizing is internal to `pysimbay` and uses
`particles_per_actor=500` unless overridden by the constructor or
`PYSIMBAY_PARTICLES_PER_ACTOR`:

```python
def shard_sizes(total: int, max_size: int) -> list[int]:
    if total <= 0:
        raise ValueError("NUM_PARTICLES must be positive")
    if max_size <= 0:
        raise ValueError("PARTICLES_PER_ACTOR must be positive")
    shard_count = math.ceil(total / max_size)
    sizes = [max_size] * shard_count
    sizes[-1] = total - max_size * (shard_count - 1)
    return sizes
```

For example, `num_particles=1200` and `particles_per_actor=500` creates
`[500, 500, 200]`.

## Prometheus metrics

Start the scrape endpoint in the process that owns the particle filter:

```python
from pysimbay import start_metrics_server

start_metrics_server()
```

Prometheus environment variables defined by PySimbay:

- `PYSIMBAY_PROMETHEUS_SERVER_IP`: bind address for the scrape endpoint.
  Default: `0.0.0.0`.
- `PYSIMBAY_PROMETHEUS_SERVER_PORT`: bind port for the scrape endpoint.
  Default: `8000`.
- `PYSIMBAY_CONTROL_DEADLINE_MS`: optional control-loop deadline in
  milliseconds. When set, PySimbay exports deadline margin and pass/fail gauges
  for each step.

PySimbay also uses these metric-related env vars in distributed runs:

- `PYSIMBAY_PARTICLES_PER_ACTOR`: shard size used to size actor groups when
  distributed execution is enabled. Default: `500` in the Ray path.
- `PYSIMBAY_NUM_CPUS_PER_ACTOR`: CPU request per actor for distributed runs.
  Default: `1.0` in the Ray path.
- `PYSIMBAY_NUM_GPUS_PER_ACTOR`: GPU request per actor for distributed runs.
  Default: `0.25` in the Ray path.
- `PYSIMBAY_RAY_ADDRESS`: Ray address used by distributed runs. If set, the
  controller and actors connect to that Ray cluster instead of local mode.
- `PYSIMBAY_RAY_OTLP_ENDPOINT`: optional OTLP endpoint override for Ray
  workers.
- `PYSIMBAY_RAY_OTLP_PROTOCOL`: optional OTLP protocol override for Ray
  workers.

Explicit `start_metrics_server(port=..., addr=...)` arguments override the
environment variables.

## OpenTelemetry traces

PySimbay initializes OpenTelemetry in Ray workers and lets Ray propagate trace
context across controller and actor calls through Ray's tracing startup hook.
Each Ray process exports spans to the OTLP endpoint configured by
`PYSIMBAY_OTLP_ENDPOINT` or `OTEL_EXPORTER_OTLP_ENDPOINT`, defaulting to the
Tempo OTLP HTTP receiver at
`http://tempo.observability.svc.cluster.local:4318`.

The startup hook is `pysimbay.tracing:setup_tracing`. It must be importable on
the Ray head and worker pods. Sweep code opens one controller-owned root span
before the polling loop and closes it after the sweep exits. `predict()`,
`record_state()`, and other loop phases stay under that single trace while
preserving context across Ray RPC boundaries.

Every sweep cycle is recorded as events on the root span, including resample
decisions and effective sample size. To keep Tempo readable, detailed
controller/actor child spans are emitted for 50% of complete cycles under a
`RayParticleFilterController.cycle` parent span.

When the local driver runs outside Kubernetes and the endpoint is an in-cluster
`*.svc.cluster.local` address, PySimbay still creates spans and propagates trace
context to Ray actors, but skips exporting from the local process. Ray pods keep
exporting to Tempo. Set `PYSIMBAY_OTLP_EXPORT=true` to force local export, for
example when using a localhost port-forward endpoint.

For a local driver plus in-cluster Ray workers, forward Tempo locally with:

```bash
kubectl port-forward -n observability svc/tempo 4318:4318
```

Then run the driver with `PYSIMBAY_OTLP_ENDPOINT=http://127.0.0.1:4318`,
`PYSIMBAY_OTLP_PROTOCOL=http/protobuf`, and `PYSIMBAY_OTLP_EXPORT=true`.
PySimbay will keep Ray worker exports pointed at the in-cluster Tempo service.
Set `PYSIMBAY_RAY_OTLP_ENDPOINT` / `PYSIMBAY_RAY_OTLP_PROTOCOL` only if Ray
workers need a non-default endpoint.

After each `ParticleFilter.step(...)`, `ParticleFilterRegularized.step(...)`, or
`RayWarpParticleFilter.step(...)`, PySimbay exports the latest per-step values
as Prometheus gauges. All metric names use the `pysimbay_` prefix.

Expected metrics:

- `pysimbay_step_index`
- `pysimbay_timestamp_s`
- `pysimbay_num_particles`
- `pysimbay_particle_dim`
- `pysimbay_shard_size`
- `pysimbay_max_shard_size`
- `pysimbay_num_gpus_per_actor`
- `pysimbay_total_gpu_allocation`
- `pysimbay_actors_per_gpu_capacity`
- `pysimbay_step_time_ms`
- `pysimbay_control_deadline_ms`
- `pysimbay_deadline_margin_ms`
- `pysimbay_deadline_met`
- `pysimbay_throughput_particles_per_s`
- `pysimbay_throughput_steps_per_s`
- `pysimbay_particle_state_bytes`
- `pysimbay_process_rss_bytes`
- `pysimbay_predict_time_ms`
- `pysimbay_likelihood_time_ms`
- `pysimbay_normalize_time_ms`
- `pysimbay_resample_time_ms`
- `pysimbay_state_sync_time_ms`
- `pysimbay_ess`
- `pysimbay_ess_ratio`
- `pysimbay_resampled`
- `pysimbay_weight_entropy`
- `pysimbay_extinction_reset`
- `pysimbay_estimate_mean`
- `pysimbay_estimate_std`
- `pysimbay_likelihood_max`
- `pysimbay_likelihood_mean`
- `pysimbay_likelihood_min`
- `pysimbay_num_zero_likelihood_particles`
- `pysimbay_sync_count`
- `pysimbay_error_count`

Labels:

- `backend`: `cpu`, `warp`, or `ray-warp`.
- `num_shards`: `1` for local filters, or the Ray actor count.
- `shard_size`: requested particles per actor, `P`.
- `num_gpus_per_actor`: fractional GPU allocation requested for each Ray actor.
- `dimension`: present only on `pysimbay_estimate_mean` and
  `pysimbay_estimate_std`.

Prometheus metrics are numeric, so `backend` and `num_shards` are labels rather
than standalone `pysimbay_backend` / `pysimbay_num_shards` samples.

### Common problems

### Cluster


- Kubernetes GPU containers fail with: `failed to initialize NVML: Driver/library version mismatch`
    - check `nvidia-smi`
    - if that fails run `sudo apt install nvidia-utils-<version>-server`



import mujoco
import mujoco.viewer

model = mujoco.MjModel.from_xml_path("model.xml")
data = mujoco.MjData(model)

# Option A: Track with a manual step loop counter
step_count = 0

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        mujoco.mj_step(model, data)
        step_count += 1
        
        # Option B: Calculate step directly from the simulation time
        current_step_calc = int(data.time / model.opt.timestep)
        
        # View the current step in your console
        print(f"Current Step (Counter): {step_count} | Calculated Step: {current_step_calc}")
        
        viewer.sync()
