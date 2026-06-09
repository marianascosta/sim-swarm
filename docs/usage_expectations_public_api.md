# Usage Expectations and Ideal Public API

PySimbay exists for robotics researchers who need to run particle-filter based
state estimation inside interactive robot experiments. In the surrounding Simbay
project, the immediate workflow is active tactile estimation: a Franka arm sweeps
across an object, records contact or force/torque evidence, and updates a
particle filter over hidden object state.

The library should let robotics PhD engineers keep their experiment code focused
on the robot, the task, and the estimator design. PySimbay should own the
repetitive and performance-sensitive parts: particle bookkeeping, batched MuJoCo
Warp simulation, Ray sharding, telemetry, and data movement.

## Primary Usage Context

The parent project currently contains three families of experiments.

Active pose estimation
: Estimate object position or planar pose from sweep interactions. The robot
  moves from a start pose to an end pose, contact/no-contact observations update
  the particle weights, and the next sweep can be planned from the current
  estimate.

Physical-property estimation
: Estimate latent object properties such as mass from force or torque evidence.
  The same particle-filter loop applies, but particles represent object
  parameters instead of object pose.

Scaling and deployment studies
: Compare CPU per-particle simulation, single-GPU batched MuJoCo Warp, and
  Ray-distributed batched execution. Researchers vary particle count, shard size,
  GPU fraction per actor, deadline, and telemetry settings.

The library should support all three without hard-coding one robot, object,
sensor, motion primitive, or likelihood model.

## User Expectations

Robotics researchers using PySimbay should be able to:

- Bring their own MuJoCo model, robot wrapper, object names, sensors, and task
  geometry.
- Choose the state being estimated: 1D position, 2D position, planar pose,
  object mass, friction, restitution, geometry parameters, or a custom vector.
- Choose the observation model: binary contact, force vector, torque vector,
  thresholded sensor event, pose measurement, custom learned likelihood, or a
  hybrid model.
- Choose the motion model: static object, kinematic propagation, dynamics-based
  propagation, scripted robot sweep, replayed real trajectory, or custom model.
- Run the same estimator locally for debugging and remotely on Ray for scale.
- Control performance knobs explicitly: particle count, device, shard size, GPU
  fraction, contact limits, joint limits, resampling threshold, and sync policy.
- Inspect estimates, particles, weights, history, metrics, and traces without
  depending on private implementation classes.
- Use the API from short scripts, notebooks, long robot experiments, and
  Kubernetes/Ray jobs.

The API should favor explicit configuration over hidden defaults. Defaults are
useful for demos, but advanced users must be able to override every robotics
assumption.

## Configurability Requirements

Robotics experiments vary more than typical application workloads. The public API
should make these axes configurable.

Robot and simulator configuration:

- MuJoCo XML path or already-loaded `mujoco.MjModel` and `mujoco.MjData`.
- Robot adapter implementation for real robot, CPU MuJoCo, or MuJoCo Warp.
- Object body name, free-joint address behavior, end-effector site name, force
  sensor name, torque sensor name, and gripper control mapping.
- Timestep, solver settings, contact limits, joint limits, and Warp device.
- Host synchronization policy for state and sensor reads.

State-space configuration:

- Particle dimension and names.
- Lower and upper bounds per dimension.
- Optional constraints or projection after propagation and resampling.
- Initial particle sampler, including uniform, Gaussian, grid, replayed prior,
  and user-supplied samples.
- Estimate reducer, including weighted mean, weighted median, MAP particle, and
  custom estimator.

Motion-model configuration:

- Static state propagation for pure parameter estimation.
- Pose propagation from batched physics state.
- Parameter injection into MuJoCo model fields such as mass, friction, and
  geometry.
- Control-input schema, including joints, velocities, gripper width, target pose,
  and replayed trajectory sample.
- Real-state schema, including `qpos`, `qvel`, `ctrl`, end-effector pose, and
  contact state.

Measurement-model configuration:

- Sensor source and sensor name.
- Observation schema and units.
- Contact threshold and hysteresis.
- Likelihood shape, including binary penalties, Gaussian noise, robust kernels,
  learned likelihoods, and mixed sensor likelihoods.
- Handling of missing, stale, delayed, or asynchronous observations.

Execution configuration:

- Local, single-GPU batched, and Ray-distributed modes.
- `num_particles`, `particles_per_actor`, `num_gpus_per_actor`,
  `num_cpus_per_actor`, Ray address, runtime environment, and working directory.
- Snapshot policy, history policy, and data-transfer policy.
- Deterministic seeding for reproducible experiments.

Telemetry configuration:

- Prometheus metrics bind address and port.
- Control-loop deadline in milliseconds.
- OTLP endpoint and protocol.
- Trace sampling behavior.
- Benchmark CSV export and plotting output directory.

## Ideal API Shape

The ideal public API should separate experiment configuration from execution.
The current builders are useful, but researchers will need a more composable
surface as experiments expand.

Recommended public concepts:

- `ParticleFilterConfig`: particle count, bounds, sampler, ESS threshold,
  resampling policy, seed, estimate reducer, and history policy.
- `MujocoWarpSimulationConfig`: MuJoCo model/data or XML path, object names,
  sensor names, timestep, contact capacity, solver options, and device.
- `RayExecutionConfig`: Ray address, runtime environment, shard size, GPU/CPU
  allocation, actor naming, startup hooks, and shutdown policy.
- `TelemetryConfig`: Prometheus, tracing, deadline, and benchmark export
  settings.
- `MotionModel` and `MeasurementModel` protocols with stable method contracts.
- `ParticleFilterHandle`: common local and Ray facade interface.
- `ObservationEvent` and `ObservationSource`: live event interface for robot
  loops.
- `ExperimentRecorder`: optional utility for particles, estimates, observations,
  metrics, and replay data.

The simple path should remain short:

```python
from pysimbay import build_pose_contact_filter

pf = build_pose_contact_filter(
    num_particles=2_000,
    bounds={"x": (0.45, 0.65), "y": (0.05, 0.25)},
    xml_path="models/scene.xml",
    object_body="object",
    torque_sensor="hand_torque",
    device="cuda:0",
)
```

The advanced path should be explicit:

```python
from pysimbay import (
    MujocoWarpSimulationConfig,
    ParticleFilterConfig,
    RayExecutionConfig,
    TelemetryConfig,
    build_particle_filter,
)

pf = build_particle_filter(
    filter=ParticleFilterConfig(
        num_particles=20_000,
        bounds={"x": (0.45, 0.65), "y": (0.05, 0.25), "theta": (-3.14, 3.14)},
        ess_threshold_ratio=0.5,
        seed=7,
        estimate="weighted_mean",
        history="estimates_only",
    ),
    simulation=MujocoWarpSimulationConfig(
        xml_path="models/scene.xml",
        object_body="object",
        ee_site="pinch_site",
        force_sensor="hand_force",
        torque_sensor="hand_torque",
        dt=0.001,
        nconmax=64,
        njmax=512,
        device="cuda:0",
    ),
    motion="object_pose_from_sweep",
    measurement="binary_contact",
    execution=RayExecutionConfig(
        address="ray://10.0.0.2:10001",
        particles_per_actor=500,
        num_gpus_per_actor=0.25,
    ),
    telemetry=TelemetryConfig(
        prometheus_port=8000,
        control_deadline_ms=50,
        otlp_endpoint="http://tempo:4318",
    ),
)
```

## Explicit Ideal Use Cases

### 1. Local Simulated 2D Pose Estimation

Goal:
: Estimate object `(x, y)` in a local MuJoCo scene while developing a sweep
  policy.

Expected API:

```python
pf = pysimbay.pose_filter(
    state=["x", "y"],
    bounds={"x": (0.50, 0.60), "y": (0.10, 0.20)},
    simulation=sim_config,
    measurement=pysimbay.BinaryContact(sensor="hand_torque", threshold=0.3),
    execution="local",
)

for event in sweep_events(robot):
    pf.step(event.control, event.observation, event.current_state)
    estimate = pf.estimate()
```

Why it matters:
: This is the daily development loop. It must be easy to run without a Ray
  cluster and easy to debug with small particle counts.

### 2. Real Robot Contact Localization

Goal:
: Run the same estimator while the real robot executes a sweep and the simulator
  particles replay the measured robot state.

Expected API:

```python
source = RealRobotSweepSource(robot, skill="sweep_until_contact")
pf = pysimbay.pose_filter(
    state=["x", "y"],
    bounds=workspace_bounds,
    simulation=sim_config,
    measurement=pysimbay.BinaryContact(sensor="hand_torque"),
    execution=ray_config,
)

for event in source:
    pf.step(event.control, event.observation, event.current_state)
    planner.update_object_estimate(pf.estimate())
```

Why it matters:
: Real robot loops need predictable deadlines, robust stale-data handling, and
  explicit control over when host and device state are synchronized.

### 3. Planar Pose Estimation With Orientation

Goal:
: Estimate `(x, y, theta)` for objects whose orientation affects contact timing.

Expected API:

```python
pf = pysimbay.pose_filter(
    state=["x", "y", "theta"],
    bounds={
        "x": (0.45, 0.65),
        "y": (0.05, 0.25),
        "theta": (-3.14159, 3.14159),
    },
    simulation=sim_config,
    motion=pysimbay.ObjectFreeJointPose(body="object"),
    measurement=pysimbay.BinaryContact(sensor="hand_torque"),
)
```

Why it matters:
: Researchers should not have to hand-write MuJoCo `qpos` address logic or
  quaternion conversion for common free-joint pose states.

### 4. Mass Estimation From Force Evidence

Goal:
: Estimate object mass using force or torque evidence while pose is known or
  controlled.

Expected API:

```python
pf = pysimbay.parameter_filter(
    state=["mass"],
    bounds={"mass": (0.02, 2.0)},
    simulation=sim_config,
    motion=pysimbay.ModelParameterInjection(body="object", field="mass"),
    measurement=pysimbay.GaussianSensor(sensor="hand_force_z", sigma=0.05),
)
```

Why it matters:
: The library should support latent physical-property estimation, not only
  position estimation.

### 5. Mixed State Estimation

Goal:
: Estimate pose and physical parameters together, for example
  `(x, y, theta, mass, friction)`.

Expected API:

```python
pf = pysimbay.particle_filter(
    state=["x", "y", "theta", "mass", "friction"],
    bounds=joint_bounds,
    simulation=sim_config,
    motion=[
        pysimbay.ObjectFreeJointPose(body="object"),
        pysimbay.ModelParameterInjection(body="object", fields=["mass", "friction"]),
    ],
    measurement=pysimbay.CompositeLikelihood([
        pysimbay.BinaryContact(sensor="hand_torque"),
        pysimbay.GaussianSensor(sensor="hand_force", covariance=force_cov),
    ]),
)
```

Why it matters:
: Research experiments often move from one-dimensional demonstrations to joint
  latent-state estimation. The API should compose models instead of requiring a
  new bespoke class for every paper experiment.

### 6. Ray-Distributed Deadline Experiment

Goal:
: Find the largest particle count that satisfies a control-loop deadline.

Expected API:

```python
pf = pysimbay.pose_filter(
    state=["x", "y"],
    bounds=workspace_bounds,
    simulation=sim_config,
    measurement=pysimbay.BinaryContact(sensor="hand_torque"),
    execution=pysimbay.RayExecutionConfig(
        address=ray_address,
        particles_per_actor=500,
        num_gpus_per_actor=0.25,
    ),
    telemetry=pysimbay.TelemetryConfig(
        prometheus_port=8000,
        control_deadline_ms=50,
    ),
)
```

Why it matters:
: Scaling studies need first-class knobs for shard size, fractional GPU use, and
  deadline metrics. These should not be hidden in scripts.

### 7. Custom Likelihood Research

Goal:
: Replace binary contact with a learned or analytical likelihood while keeping
  PySimbay's particle bookkeeping and execution backend.

Expected API:

```python
class LearnedContactLikelihood(pysimbay.MeasurementModel):
    def compute_likelihoods(self, particles, observation, simulation):
        features = simulation.sensor_batch(["hand_force", "hand_torque"])
        return model.predict_likelihood(particles, features, observation)

pf = pysimbay.particle_filter(
    config=filter_config,
    simulation=sim_config,
    motion=motion_model,
    measurement=LearnedContactLikelihood(),
    execution=execution_config,
)
```

Why it matters:
: The library should be a research substrate. Users must be able to swap in new
  likelihood models without forking the filter or Ray execution layer.

### 8. Offline Replay and Regression

Goal:
: Replay a recorded robot trajectory and observation stream to compare estimator
  changes.

Expected API:

```python
run = pysimbay.load_recording("outputs/sweep_2026_06_09")
pf = pysimbay.build_particle_filter(config=run.filter_config)

for event in run.events:
    pf.step(event.control, event.observation, event.current_state)

report = pysimbay.compare_estimates(run.ground_truth, pf.history())
```

Why it matters:
: Research code needs reproducibility. Offline replay should use the same public
  filter interface as online robot control.

### 9. Notebook-First Diagnostics

Goal:
: Inspect particle collapse, ESS, likelihood distributions, and failed contact
  assumptions from a notebook.

Expected API:

```python
snapshot = pf.snapshot(include_particles=True, include_history=True)
pysimbay.plot_particles(snapshot, dims=("x", "y"))
pysimbay.plot_weight_diagnostics(snapshot)
pysimbay.plot_step_metrics(snapshot.metrics)
```

Why it matters:
: PhD workflows include hypothesis testing and figure generation. Diagnostics
  should be accessible without reading private arrays from actors.

### 10. Multi-Object or Multi-Sensor Extension

Goal:
: Estimate state for multiple objects or use several sensors in one likelihood.

Expected API:

```python
pf = pysimbay.particle_filter(
    state=[
        "block_a.x", "block_a.y",
        "block_b.x", "block_b.y",
    ],
    bounds=multi_object_bounds,
    simulation=sim_config,
    motion=pysimbay.MultiBodyPose(["block_a", "block_b"]),
    measurement=pysimbay.CompositeLikelihood([
        pysimbay.BinaryContact(sensor="left_finger_torque"),
        pysimbay.BinaryContact(sensor="right_finger_torque"),
    ]),
)
```

Why it matters:
: The API should not bake in one body called `object` or one torque sensor called
  `hand_torque`. Those names should be defaults, not assumptions.

## What the API Should Avoid

- Hidden global state that changes estimator behavior between runs.
- Hard-coded model paths, body names, sensor names, or workspace bounds.
- Requiring users to edit library internals to add a new state dimension.
- Returning Ray actor handles as the main way to inspect state.
- Implicit transfer of full particle arrays on every distributed step.
- Requiring a live GPU or Ray cluster for offline plotting and replay.
- Mixing robot skill planning code into the particle-filter core.

## Documentation Expectations

The public documentation should include:

- A quickstart for local simulated contact localization.
- A real-robot integration guide showing `ObservationEvent` and
  `LatestEventMailbox`.
- A Ray deployment guide with particle count, shard size, GPU fraction, and
  deadline guidance.
- A custom motion model guide.
- A custom measurement model guide.
- A replay and diagnostics guide.
- A table mapping common robotics tasks to state, motion model, measurement
  model, and execution backend choices.

## Design North Star

PySimbay should feel like a configurable robotics estimation toolkit, not a
single experiment script wrapped as a package. The ideal API gives researchers a
small simple path for the common contact-localization demo, then exposes enough
configuration to support new robots, new sensors, new latent variables, new
likelihood models, and distributed execution without rewriting the core filter.
