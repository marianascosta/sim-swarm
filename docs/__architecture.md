# PySimbay Architecture

Problem-agnostic runtime for simulation-based Bayesian particle estimation.
Users define inference problems; the runtime provides robot interfaces,
simulation backends, local/distributed particle-filter execution,
observability, and experiment tooling.

---

## 1. System Overview

```
┌──────────────────────────────────────────────────────────────────┐
│ DEVICE (driver process)                                          │
│                                                                  │
│  Robot ──read──► Problem ──extract──► control, observation, state │
│                                          │                       │
│                                     api.run()                    │
│                                          │                       │
│                              ┌───────────┴───────────┐           │
│                              │                       │           │
│                         [local]                 [distributed]    │
│                        LocalFilter              RayFilter        │
│                              │                       │           │
│                              │              ray.get(1 call/step) │
└──────────────────────────────┼───────────────────────┼───────────┘
                               │                       │
                               ▼                       ▼
                          Workers (in-proc)    _RemoteController (Ray actor)
                                                       │
                                                  LocalFilter
                                                       │
                                                  Workers (in-proc)
```

Two execution paths, identical driver loop. In distributed mode the entire
filter runs inside a single Ray actor — the driver pays one network
round-trip per step, not N×M.

---

## 2. Entry Point

Single function in `pysimbay.api`:

```python
def run(problem, steps, backend, scene, robot?) -> Result
```

This is the composition root. It:
1. Calls `setup_observability()` (logging + Prometheus metrics server)
2. Initialises particles from the problem's bounds or custom prior
3. Builds `LocalFilter` or `RayFilter` based on `backend.execution`
4. Runs the inference loop: robot reads → problem extracts → filter steps

The robot stays in the loop. Observations are never pre-computed — they
arrive from the physical or simulated sensor at each timestep.

---

## 3. DTOs (Data Transfer Objects)

All frozen dataclasses in `pysimbay.types`:

```
Scene                          # What to simulate
  ├── model: str?              # MuJoCo XML path
  ├── object_props: dict       # body properties (mass, size, ...)
  ├── dt: float?               # timestep
  └── object_body/force_sensor/torque_sensor/ee_site: str  # named entities

Backend                        # How to execute
  ├── particles: int           # total particle count
  ├── execution: auto|local|distributed
  ├── physics: none|cpu|warp   # simulation backend
  ├── particles_per_actor: int?     # shard size → derives num_workers
  ├── gpus_per_actor: float?        # fractional GPU per worker
  ├── cpus_per_actor: float?
  ├── ray_address: str?             # Ray head node
  ├── runtime_env: dict?            # Ray runtime env (py_modules, env_vars)
  └── device, nconmax, njmax, ...   # MuJoCo/Warp tuning

Step                           # One timestep of input
  ├── control: dict            # actuator commands
  ├── observation: dict?       # sensor readings (if pre-recorded)
  └── state: dict?             # sim state override

Result                         # Output
  ├── estimate: Any            # decoded parameter estimate
  ├── particles: ndarray       # final particle cloud (N, D)
  ├── weights: ndarray         # final weights (N,)
  ├── history: dict            # per-step particles/estimates/weights
  └── metrics: Any?            # last StepMetricSnapshot
```

### DTO flow

```
User provides:  Scene + Backend + list[Step] + Robot?
                        │
                  Problem.extract_control(step)
                  Problem.extract_observation(robot, step)
                        │
                        ▼
Filter receives: control: dict, observation: dict, state: dict
                        │
                  Worker.predict(control) → Worker.score(observation)
                        │
                        ▼
Output:          Result{estimate, particles, weights, history, metrics}
```

---

## 4. Extension Points

### Problem (ABC, `pysimbay.problem`)

User's main extension point. One per estimation task.

```python
class Problem(ABC):
    bounds() -> (lower, upper)                    # particle state bounds
    likelihood() -> Likelihood                    # scoring strategy
    propagate(particles, control) -> ndarray      # motion model (default: identity)
    sync(particles, sim, state)                   # sync sim to particle states
    extract_control(step) -> dict                 # control from Step
    extract_observation(robot?, step) -> dict     # observation from Robot/Step
    initial_state(robot?) -> dict                 # initial conditions
    decode(particles, weights) -> Any             # custom estimate (default: weighted mean)
    initial_particles(n, rng) -> ndarray?         # custom prior
```

### Likelihood (ABC, `pysimbay.likelihood`)

Scores particles against observations. Handles weight update, resampling decision, and regularised resampling.

```python
class Likelihood(ABC):
    score(particles, predicted, observed) -> ndarray   # per-particle likelihood
    update_weights(weights, likelihoods) -> ndarray    # Bayesian weight update
    should_resample(weights) -> bool                   # ESS threshold check
    resample(particles, weights, bounds, rng) -> (particles, weights)
        # systematic resampling + Cholesky kernel density jitter
```

Implementations: `GaussianLikelihood`, `ProximityLikelihood`.

### Simulation (ABC, `pysimbay.simulation.base`)

N parallel physics worlds. Problem-agnostic.

```python
class Simulation(ABC):
    num_worlds: int
    reset(state?)              # initialise all worlds
    apply_control(control)     # broadcast actuator commands
    step(n=1)                  # advance physics
    get_observation() -> dict  # predicted sensor readings from all worlds
    get_robot(idx) -> Robot    # per-world robot view
    get_state() / set_state(state)
    reorder_state(ancestry)    # post-resampling particle shuffle
    close()
```

### Robot (ABC, `pysimbay.robot.base`)

Physical or simulated robot. Lives on the driver.

```python
class Robot(ABC):
    apply_control(control)            # dispatch joints + gripper
    read_observation() -> dict        # full sensor snapshot
    get_state() / set_state(state)
    move_joints(pos)                  # abstract
    get_joints_pos/vel() -> ndarray   # abstract
    get_ee_pos() -> ndarray           # abstract
    get_force_reads() -> ndarray      # abstract
    get_torque_reads() -> ndarray     # abstract
```

---

## 5. Implementations

### Simulation backends

| Class             | Backend    | Location                     |
|-------------------|------------|------------------------------|
| `NullSimulation`  | none       | `simulation/null.py`         |
| `MujocoSimulation`| cpu        | `simulation/mujoco.py`       |
| `WarpSimulation`  | warp (GPU) | `simulation/warp.py`         |

Factory: `build_simulation(scene, backend, num_worlds)` dispatches on `backend.physics`.

### Robot implementations

| Class        | Context                          |
|--------------|----------------------------------|
| `MujocoRobot`| CPU MuJoCo sim on the driver     |
| `WarpRobot`  | GPU Warp sim on the driver       |
| `RealRobot`  | ROS 2 Franka (rclpy subscribers) |

### Problem implementations

| Class              | Parameter            | Location                  |
|--------------------|----------------------|---------------------------|
| `MassProblem`      | Object mass (1D)     | `examples/mass.py`        |
| `Position2DProblem`| Object position (2D) | `examples/position_2d.py` |

---

## 6. Filter Architecture

### Worker (`filter/worker.py`)

Smallest execution unit. Owns a particle shard, a Simulation, and model refs.

```
Worker
  ├── particles: ndarray (shard_size, D)
  ├── weights: ndarray (shard_size,)
  ├── problem: Problem
  ├── likelihood: Likelihood
  └── simulation: Simulation (shard_size worlds)

sync(state)    → simulation.set_state + problem.sync
predict(ctrl)  → problem.propagate + simulation.apply_control + simulation.step
score(obs)     → simulation.get_observation + likelihood.score
```

### LocalFilter (`filter/local.py`)

In-process filter. Owns 1+ Workers. Runs predict/score/update/resample
sequentially across workers. All calls are local function calls.

```
LocalFilter
  ├── workers: list[Worker]
  ├── likelihood: Likelihood
  └── bounds, rng, history, ...

step(control, observation, state):
  for w in workers: w.sync(state)
  for w in workers: w.predict(control)
  likelihoods = concat(w.score(observation) for w)
  weights = likelihood.update_weights(weights, likelihoods)
  if should_resample: resample + scatter to workers
```

### RayFilter (`filter/ray.py`)

Driver-side thin handle. Creates a single `_RemoteController` Ray actor.
Each `step()` call is one `ray.get()` round-trip.

```
RayFilter (driver)
  └── _RemoteController (Ray actor)
        └── LocalFilter
              └── Workers (in-process on Ray node)
```

The `_RemoteController`:
- Calls `setup_observability()` on init (Prometheus + logging on the remote)
- Creates local Workers with `build_simulation` for each shard
- Wraps a `LocalFilter` — all worker coordination is in-process
- Exposes `initialize`, `step`, `snapshot`, `close`

---

## 7. Data Flow per Step

### Local mode

```
Robot.read_observation()
  │
  ▼
Problem.extract_control(step) ──► control: dict
Problem.extract_observation(robot, step) ──► observation: dict
  │
  ▼
LocalFilter.step(control, observation, state)
  │
  ├── Worker[0..N].sync(state)           # set sim state, sync particles
  ├── Worker[0..N].predict(control)      # propagate + physics step
  ├── Worker[0..N].score(observation)    # get predicted obs → score
  ├── Likelihood.update_weights()        # Bayesian weight update
  ├── Likelihood.should_resample()       # ESS < N/2 ?
  └── Likelihood.resample()             # systematic + Cholesky jitter
  │
  ▼
record_step_metrics(snapshot) ──► Prometheus gauges
```

All in one process. Zero serialisation.

### Distributed mode

```
DEVICE                          │  REMOTE (Ray actor)
                                │
Robot.read_observation()        │
  │                             │
Problem.extract_*()             │
  │                             │
  ▼                             │
RayFilter.step(ctrl, obs, st)   │
  │                             │
  │  ray.get(controller         │
  │    .step.remote(ctrl,obs,st))──────► _RemoteController.step()
  │                             │          │
  │                             │    LocalFilter.step()
  │                             │          │
  │                             │    Worker[0..N] (local calls)
  │                             │          │
  │                             │    record_step_metrics → Prometheus
  │  ◄──────────────────────────│          │
  │         (None)              │          done
  │                             │
RayFilter.record()              │
  │                             │
  │  ray.get(controller         │
  │    .snapshot.remote()) ───────────► return {particles, weights,
  │                             │              estimate, metrics}
  │  ◄──────────────────────────│
  ▼                             │
history.append(snapshot)        │
```

Two round-trips per step: `step` (fire command) + `record` (fetch state).
Worker-to-worker communication: zero (all in-process inside the actor).

---

## 8. Observability Stack

### Logging (`pysimbay.logging`)

- `setup_logging()` configures Python root logger
- Format: `%(asctime)s %(levelname)s %(name)s %(message)s`
- Level controlled by `PYSIMBAY_LOG_LEVEL` env var (default: INFO)

### Prometheus Metrics (`pysimbay.metrics`, `pysimbay.diagnostics`)

- `start_metrics_server()` starts `prometheus_client` HTTP server (default `:8000`)
- Env vars: `PYSIMBAY_PROMETHEUS_SERVER_IP`, `PYSIMBAY_PROMETHEUS_SERVER_PORT`
- `setup_observability()` called at `api.run()` entry and `_RemoteController` init

Per-step gauges (all labelled by `backend`, `num_shards`, `shard_size`, `num_gpus_per_actor`):

| Metric | Description |
|--------|-------------|
| `pysimbay_step_index` | Current step |
| `pysimbay_step_time_ms` | Total step wall time |
| `pysimbay_predict_time_ms` | Predict phase time |
| `pysimbay_likelihood_time_ms` | Likelihood phase time |
| `pysimbay_resample_time_ms` | Resample phase time |
| `pysimbay_ess` / `pysimbay_ess_ratio` | Effective sample size |
| `pysimbay_num_particles` | Total particle count |
| `pysimbay_throughput_particles_per_s` | Processing rate |
| `pysimbay_estimate_mean` | Per-dimension weighted mean |
| `pysimbay_estimate_std` | Per-dimension weighted std |
| `pysimbay_weight_entropy` | Weight distribution health |
| `pysimbay_extinction_reset` | Particle extinction events |

Counters: `pysimbay_resample_count_total`, `pysimbay_extinction_resets_total`, `pysimbay_input_events_total`.

`build_step_snapshot()` computes all stats from raw arrays.
`record_step_metrics()` pushes the snapshot to Prometheus gauges.

### OpenTelemetry Tracing (`pysimbay.tracing`)

- OTLP exporter (HTTP/protobuf or gRPC) to Tempo
- Env vars: `PYSIMBAY_OTLP_ENDPOINT`, `PYSIMBAY_OTEL_SERVICE_NAME`, `PYSIMBAY_OTLP_PROTOCOL`
- Default endpoint: `http://tempo.observability.svc.cluster.local:4318`
- `@trace_methods` decorator instruments all methods on a class
- `start_trace_span` / `inject_trace_context` for manual span management
- Auto-detects Kubernetes environment; skips export when running locally

---

## 9. Performance-Critical Components

### Resampling (`Likelihood.resample`)

Systematic resampling + kernel density regularisation (Cholesky jitter).
Runs on the controller (not per-worker) over the full concatenated particle
array. Cost: O(N log N) for `searchsorted` + O(N×D²) for Cholesky.

### Weight update (`Likelihood.update_weights`)

Element-wise multiply + normalise. Extinction recovery: if total weight
collapses to 0 or NaN, resets to uniform `1/N`.

### Worker.predict → simulation.step

The expensive inner loop. Each worker runs `num_worlds` physics steps.
For `WarpSimulation` this is a batched GPU kernel. For `MujocoSimulation`
this is sequential CPU MuJoCo calls.

### Network round-trips (distributed mode)

| What | Count per step | Payload |
|------|----------------|---------|
| `controller.step.remote()` | 1 | control + observation + state (small dicts) |
| `controller.snapshot.remote()` | 1 | particles `(N,D)` + weights `(N,)` + estimate `(D,)` |

Previous architecture had 4N `ray.get` barriers per step (N actors × 4
phases). Current architecture: 2 round-trips to 1 actor.

### Prometheus metric recording

`record_step_metrics()` sets ~30 gauges per step. All are label lookups +
`set()` calls — microsecond-scale. No allocation.

---

## 10. Experiment Runner (`demo/run_experiment.py`)

Dynamic experiment script. Takes a dict of resource allocation params:

```python
{
    "name": "4w_500p_half_gpu",
    "num_particles_total": 2000,
    "particles_per_worker": [500, 500, 500, 500],
    "gpu_fraction_per_worker": 0.5,
    "node_gpu_capacity": 1.0,
}
```

Derives: `num_workers = len(particles_per_worker)`,
`workers_per_node = node_gpu_capacity / gpu_fraction_per_worker`,
`num_nodes = ceil(num_workers / workers_per_node)`.

Validates: `sum(particles_per_worker) == num_particles_total`.

Logs full topology before each run. Prints summary table with estimated
mass, error, duration, workers, nodes.

---

## 11. Dependency Graph

```
User Code
  │  provides: Problem subclass + Likelihood
  │
  ▼
api.run()                                ← sole composition root
  │
  ├── setup_observability()              ← logging + Prometheus
  ├── Problem.bounds() / .likelihood()   ← from user
  ├── _initial_particles()               ← uniform or custom prior
  │
  ├── [local] LocalFilter
  │     └── Worker(s)
  │           ├── Problem      ← propagate + sync
  │           ├── Likelihood   ← score
  │           └── Simulation   ← physics
  │                 └── build_simulation(scene, backend, num_worlds)
  │
  └── [distributed] RayFilter
        └── _RemoteController (Ray actor)
              ├── setup_observability()
              └── LocalFilter
                    └── Worker(s)  ← same as local
```

---

## 12. Design Rules

1. New estimable parameter = new `Problem` + `Likelihood`. Never new filter or worker code.
2. Simulation layer doesn't know what parameter is estimated.
3. Ray wraps the entire filter in one actor. It does not distribute individual phases.
4. `api.run()` is the sole composition root. Lower layers never import it.
5. All user-facing DTOs are frozen dataclasses.
6. The robot stays in the loop — observations are never pre-computed.
7. Observability is set up on both driver and remote actor independently.
