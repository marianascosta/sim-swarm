# Simbay — Staff Engineering Doc

GPU-native distributed Sequential Monte Carlo (SMC) over MuJoCo / MuJoCo Warp. Estimates static physical parameters (mass, COM, friction) of a manipulated object from 6-axis wrench. Closed-loop, robot-in-loop.

Spec source: `docs/CONTEXT.md`. This doc = code-grounded view.

---

## 1. Layers (hard boundaries, CONTEXT §15.1)

| Layer | Pkg modules | Depends on | Pure? |
|---|---|---|---|
| **L0 Domain types** | `simbay.config`, `simbay.smc` | numpy only | yes |
| **L1 PF Math** | `simbay.smc`, `simbay.coordination` | L0 | yes (CPU, no I/O, no device) |
| **L2 Simulation Runtime** | `simbay.pipeline`, `simbay.sim_mujoco`, `simbay.sim_warp`, `simbay.sim_warp_state`, `simbay.parameter_dynamics`, `simbay.mujoco_utils` | L0, L1, mujoco, warp | no (device) |
| **L3 Distributed Coordination** | `simbay.runtime`, `simbay.ray_runtime`, `simbay.worker` | L0, L1; Simulator only via `Simulator` ABC | partial |
| **L4 Session / orchestration** | `simbay.session`, `simbay.sensor_trigger`, `simbay.planning`, `simbay.kinematics`, `simbay.robots` | all below | no |
| **L5 Cross-cutting** | `simbay.observability`, `simbay.logger`, `simbay.settings`, `simbay.plots` | L0 | no |

Rule: arrows go up only. L1 never imports L2/L3. L3 talks to L2 only through `Simulator` ABC.

---

## 2. Package Map

```
src/simbay/
├── __init__.py           pub API + lazy loaders
├── config.py             L0 — enums, SceneConfig, InferenceConfig, DTOs, Protocols
├── smc.py                L1 — ShardSummary, log-sum-exp, ESS, systematic resample
├── coordination.py       L1 — aggregate_shard_summaries, compute_resampling_indices
├── pipeline.py           L2 — ShardState (SoA), Simulator ABC, run_step, likelihood
├── sim_mujoco.py         L2 — MuJoCoParticleSimulator (CPU per-particle)
├── sim_warp.py           L2 — WarpSimulator (GPU batched)
├── sim_warp_state.py     L2 — Warp state helpers
├── parameter_dynamics.py L2 — prior + process noise per-particle
├── mujoco_utils.py       L2 — model load, body property mutation
├── runtime.py            L3 — InferenceBackend ABC + InProcess impl
├── ray_runtime.py        L3 — DistributedInferenceBackend (Ray actors)
├── worker.py             L3 — Shard (one shard's pipeline owner)
├── session.py            L4 — InferenceSession (lifecycle, robot loop)
├── sensor_trigger.py     L4 — SensorTriggerDetector
├── planning.py           L4 — trajectory + IK convenience
├── kinematics.py         L4 — IKProblem, MujocoPoseIK, SDLS solver
├── robots.py             L4 — BaseRobot, MujocoRobot, RealRobot
├── observability.py      L5 — OTel tracing + Prometheus metrics
├── logger.py             L5 — structured JSON logger
├── settings.py           L5 — env-driven flags
└── plots.py              L5 — diagnostic plots
```

Public API (`simbay/__init__.py`): `InferenceSession`, `SceneConfig`, `InferenceConfig`, `EstimableParameter`, `ExecutionBackend`, `FrankaSensors`, `RobotStepSample`, `ParticleWorldSnapshot`, `Shard`, `ShardState`, `Simulator`, `AllParticlesInvalidError`, `canonical_parameter_name`, `parameter_name`. Heavy modules lazy-loaded.

---

## 3. Dependency Graph (modules)

```mermaid
graph TD
  subgraph L0["L0 Domain"]
    config[config.py]
  end
  subgraph L1["L1 PF Math"]
    smc[smc.py]
    coord[coordination.py]
  end
  subgraph L2["L2 Simulation Runtime"]
    pipeline[pipeline.py]
    simmj[sim_mujoco.py]
    simwp[sim_warp.py]
    pdyn[parameter_dynamics.py]
    mjutil[mujoco_utils.py]
  end
  subgraph L3["L3 Coordination"]
    worker[worker.py]
    runtime[runtime.py]
    ray[ray_runtime.py]
  end
  subgraph L4["L4 Orchestration"]
    session[session.py]
    trig[sensor_trigger.py]
    plan[planning.py]
    kin[kinematics.py]
    robots[robots.py]
  end
  subgraph L5["L5 Cross-cut"]
    obs[observability.py]
    log[logger.py]
    settings[settings.py]
  end

  smc --> config
  coord --> smc
  pipeline --> config
  pipeline --> smc
  simmj --> pipeline
  simmj --> mjutil
  simwp --> pipeline
  simwp --> mjutil
  simwp --> pdyn
  worker --> pipeline
  worker --> smc
  worker --> config
  runtime --> worker
  runtime --> coord
  runtime --> smc
  ray --> runtime
  ray --> worker
  session --> runtime
  session --> pipeline
  session --> robots
  session --> trig
  session --> plan
  session --> config
  plan --> kin
  kin --> mjutil
  obs -.-> session
  log -.-> session
  settings -.-> session
```

---

## 4. UML Class Diagram

```mermaid
classDiagram
    class SceneConfig {
      +mjcf_path: str
      +object_name: str
      +parameter: EstimableParameter
      +object_properties: dict
      +robot_home_qpos: tuple
    }
    class InferenceConfig {
      +n_particles: int
      +n_shards: int
      +resampling_threshold: float
      +prior_bounds: tuple
      +max_steps: int
      +run_seed: int
      +process_noise_std: float
      +execution_backend: ExecutionBackend
      +worker_timeout_ms: float
      +max_missed_deadlines: int
    }
    class EstimableParameter
    class ExecutionBackend
    class WorkerStatus
    class ShardSummary {
      +shard_id: int
      +log_weight_max: float64
      +sum_exp: float64
      +sum_exp_sq: float64
      +valid_count: uint32
      +invalid_count: uint32
      +weighted_param_sum: f64[np]
      +weighted_param_sq_sum: f64[np]
    }
    class ParticleTransfer {
      +source_shard_id
      +dest_shard_id
      +source_particle_idx
      +dest_particle_idx
      +params
      +world_state: bytes
    }
    class StepMetrics
    class ShardMetrics
    class MeasurementModel {
      <<Protocol>>
      +__call__(predicted_obs, actual_obs, mask) Tensor
    }

    class ShardState {
      +shard_id
      +n_particles
      +params: f32[n,p]
      +world_state: f32[n,s]
      +log_weights: f64[n]
      +validity_mask: bool[n]
      +predicted_obs: f32[n,obs]
      +apply_validity_mask()
      +scatter_particles(idx, transfers)
      +assert_particle_count()
    }
    class Simulator {
      <<abstract>>
      +configure_parameter_dynamics()
      +initialise(state, scene, seed)
      +predict(state, ctrl)
      +simulate(state)
      +synchronise_after_resample()
      +snapshot_particle_world_state(i) bytes
      +shutdown()
    }
    class MuJoCoParticleSimulator
    class WarpSimulator
    class ParameterDynamics

    class Shard {
      +shard_id
      +status: WorkerStatus
      -_state: ShardState
      -_simulator: Simulator
      -_measurement_model: MeasurementModel
      +step(step_id, ctrl, obs) ShardSummary
      +resample(local_idx, incoming)
      +replay_step(ctrl)
      +snapshot_resampling_weights()
      +snapshot_particle_transfer()
      +record_timeout(); record_success()
      +shutdown()
    }
    class InferenceBackend {
      <<abstract>>
      +run_filter_step(step, ctrl, obs) StepMetrics
      +replay_control_step(ctrl)
      +collect_particle_params()
      +collect_particle_worlds(step)
      +teardown()
    }
    class InProcessInferenceBackend
    class DistributedInferenceBackend

    class InferenceSession {
      -_scene: SceneConfig
      -_config: InferenceConfig
      -_simulator_factory
      -_measurement_model
      -_robot: BaseRobot
      -_backend: InferenceBackend
      -_step_counter: int
      -_step_log: list~StepMetrics~
      +run() dict
      +run_from_sensor_trigger(traj) dict
      +step() StepMetrics
      +replay(traj)
      +shutdown()
      +posterior() dict
      +health() dict
    }
    class BaseRobot {
      <<abstract>>
      +move_joints(pos)
      +get_pos()
      +get_sensor_reads()
      +dt
    }
    class MujocoRobot
    class RealRobot
    class SensorTriggerDetector {
      +update(reads) bool
      +fired_metadata
    }
    class AllParticlesInvalidError

    Simulator <|-- MuJoCoParticleSimulator
    Simulator <|-- WarpSimulator
    InferenceBackend <|-- InProcessInferenceBackend
    InferenceBackend <|-- DistributedInferenceBackend
    BaseRobot <|-- MujocoRobot
    BaseRobot <|-- RealRobot

    Shard *-- ShardState
    Shard o-- Simulator
    Shard o-- MeasurementModel
    Shard ..> ShardSummary : emits
    Shard ..> ParticleTransfer : produces

    InProcessInferenceBackend *-- "n" Shard
    DistributedInferenceBackend o-- "n" Shard : as Ray actors

    InferenceSession o-- InferenceBackend
    InferenceSession o-- BaseRobot
    InferenceSession o-- SensorTriggerDetector
    InferenceSession ..> StepMetrics
    InferenceSession ..> SceneConfig
    InferenceSession ..> InferenceConfig

    WarpSimulator o-- ParameterDynamics
    MuJoCoParticleSimulator o-- ParameterDynamics
```

---

## 5. Per-Step Interaction (sequence)

7-stage worker pipeline + controller aggregation. Two sync points only (CONTEXT §10.2, §14.2).

```mermaid
sequenceDiagram
    participant U as User code
    participant S as InferenceSession
    participant R as Robot (BaseRobot)
    participant B as InferenceBackend
    participant W as Shard (worker)
    participant Sim as Simulator
    participant M as MeasurementModel
    participant C as coordination (PF math)

    U->>S: run() / step()
    loop for each step
      S->>R: move_joints(ctrl) + get_sensor_reads()
      R-->>S: RobotStepSample{ctrl, wrench}
      S->>B: run_filter_step(step_id, ctrl, obs)
      par each shard
        B->>W: step(step_id, ctrl, obs)
        W->>Sim: predict(state, ctrl)        %% stage 1
        W->>Sim: simulate(state)              %% stage 2
        Sim-->>W: predicted_obs, world_state
        W->>W: validity_mask = isfinite        %% stage 3
        W->>W: apply_validity_mask             %% stage 4
        W->>M: log_lik(pred, obs, mask)        %% stage 5
        M-->>W: log_weights
        W->>W: assert isfinite on valid        %% stage 6
        W-->>B: ShardSummary (constant size)   %% stage 7 — SYNC POINT 1
      end
      B->>C: aggregate_shard_summaries(summaries)
      C-->>B: {ess, posterior_mean/var, should_resample}
      alt ess < threshold
        B->>C: compute_resampling_indices(weights, ranges, seed)
        C-->>B: global_indices
        B->>C: partition_resampling_by_shard
        loop per dest shard
          B->>W: snapshot_particle_transfer (cross-shard only)
          W-->>B: ParticleTransfer (params + world_state)
          B->>W: resample(local_idx, incoming)   %% SYNC POINT 2
          W->>Sim: synchronise_after_resample
        end
      end
      B-->>S: StepMetrics
      S->>S: append step_log; record obs metrics
    end
    U->>S: shutdown()
    S->>B: teardown()
    B->>W: shutdown() per shard
```

---

## 6. TL;DR Data Flow

```mermaid
flowchart LR
    ROBOT[(Robot/MuJoCo)] -->|wrench obs zₜ| SESS[InferenceSession]
    SESS -->|ctrl uₜ, obs zₜ| BACK[InferenceBackend]
    BACK -->|broadcast uₜ, zₜ, step_id| SHARDS[[Shards 1..N]]

    SHARDS -->|θᵢ + uₜ| SIM[Simulator: MuJoCo/Warp]
    SIM -->|ẑᵢ predicted wrench| LIK[Likelihood p zₜ given ẑᵢ]
    LIK -->|log wᵢ| MASK[validity + finiteness assert]
    MASK -->|ShardSummary 7 scalars + posterior moments| AGG

    AGG[aggregate_shard_summaries] -->|ESS, log_norm, μ, σ²| DECIDE{ESS < τ·N?}
    DECIDE -- no --> NEXT[next step]
    DECIDE -- yes --> RES[systematic_resample → indices]
    RES -->|per-shard partition| XFER[cross-shard ParticleTransfer params+world_state]
    XFER --> SHARDS

    AGG -->|StepMetrics| SESS
    SESS -->|posterior history, health| OUT[(Result dict)]
```

Key invariants on this flow:
- 1 particle = 1 world. SoA layout. Float64 log-weights.
- Reduction payload = O(1) per shard. Resampling transfer = O(k) cross-shard.
- Two sync points per step: reduction barrier + (conditional) resampling barrier.

---

## 7. End-to-End Robot-in-Loop Inference

Full path from MJCF + robot trigger to posterior. Covers `InferenceSession.run_from_sensor_trigger` (the closed-loop path used by demos).

```mermaid
flowchart TB
    subgraph SETUP[Setup]
      A1[load MJCF mujoco_utils.load_mujoco_model]
      A2[plan_linear_trajectory + franka_solve IK]
      A3[Build SceneConfig + InferenceConfig]
      A4[Build BaseRobot Mujoco or Real]
      A5[Build simulator_factory: WarpSimulator or MuJoCoParticleSimulator]
      A6[InferenceSession __init__]
      A6 --> A6a[setup_tracing + start_metrics_server]
      A6 --> A6b[sample uniform prior → initial_params]
      A6 --> A6c[create backend: InProcess or Distributed Ray]
      A6c --> A6d[per-shard: Shard ctor → Simulator.initialise]
    end

    subgraph PRE[Pre-trigger replay]
      B1[for each ctrl in trajectory]
      B1 --> B2[robot.move_joints + get_sensor_reads]
      B2 --> B3{SensorTriggerDetector.update fired?}
      B3 -- no --> B4[backend.replay_control_step → simulators advance, NO weight update]
      B4 --> B1
      B3 -- yes --> C1
    end

    subgraph LOOP[Inference loop SMC closed loop]
      C1[robot sample ctrl + wrench obs] --> C2[backend.run_filter_step step_id]
      C2 --> C3{{per-shard parallel}}
      C3 --> D1[predict: parameter_dynamics process noise]
      D1 --> D2[simulate: Warp batched MJX or MuJoCo CPU]
      D2 --> D3[validity mask isfinite predicted_obs]
      D3 --> D4[GaussianWrench likelihood log p z given ẑ]
      D4 --> D5[assert finite log-weights on valid]
      D5 --> D6[summarise_shard_state → ShardSummary]
      D6 --> E1[aggregate_shard_summaries → ESS μ σ²]
      E1 --> E2{ESS < τ·N}
      E2 -- yes --> E3[normalise_weights + systematic_resample]
      E3 --> E4[partition_resampling_by_shard]
      E4 --> E5[cross-shard ParticleTransfer params+world_state]
      E5 --> E6[Shard.resample → Simulator.synchronise_after_resample]
      E2 -- no --> F1
      E6 --> F1[StepMetrics append; record_inference_step OTel/Prom]
      F1 --> F2{step_counter < max_steps?}
      F2 -- yes --> C1
      F2 -- no --> G1
    end

    subgraph SHUT[Shutdown + Result]
      G1[InferenceSession._build_result]
      G1 --> G2[posterior mean+var; particle_history; sensor_trigger meta; health]
      G2 --> G3[shutdown → backend.teardown → Shard.shutdown → Simulator.shutdown]
      G3 --> G4[force_flush_tracing]
    end

    A1 --> A3
    A2 --> A6
    A3 --> A6
    A4 --> A6
    A5 --> A6
    A6d --> B1
```

Failure transitions (overlay):
- Any shard timeout > `worker_timeout_ms` → `Shard.record_timeout`. After `max_missed_deadlines` consecutive → `WorkerStatus.DEAD`, excluded from aggregation.
- `summaries == []` → `AllParticlesInvalidError` → session FAILED. `shutdown()` still safe.
- NaN in log-weights of valid particles post-likelihood → ERROR (bug in measurement model).

---

## 8. Class Inventory (load-bearing only)

| Class | Module | Role |
|---|---|---|
| `InferenceSession` | session | Lifecycle + robot loop driver. Holds `_backend`, `_robot`, step log, sensor trigger. |
| `InferenceBackend` (ABC) | runtime | Contract: `run_filter_step`, `replay_control_step`, `collect_particle_*`, `teardown`. |
| `InProcessInferenceBackend` | runtime | Default. Owns `dict[shard_id, Shard]`, drives reduction + resampling sequentially. |
| `DistributedInferenceBackend` | ray_runtime | Same contract; shards = Ray actors; coordinator = Ray actor. |
| `Shard` | worker | Owns `ShardState` + `Simulator` + `MeasurementModel`. Executes the 7-stage pipeline. Tracks `WorkerStatus`. |
| `ShardState` | pipeline | SoA buffers: `params`, `world_state`, `log_weights`(f64), `validity_mask`, `predicted_obs`. Sole owner. |
| `Simulator` (ABC) | pipeline | `predict / simulate / synchronise_after_resample / snapshot_particle_world_state / shutdown`. |
| `MuJoCoParticleSimulator` | sim_mujoco | CPU per-particle MuJoCo. Test/baseline backend. |
| `WarpSimulator` | sim_warp | GPU batched MuJoCo Warp. Production backend. |
| `ParameterDynamics` | parameter_dynamics | Per-particle prior + process-noise random walk. |
| `ShardSummary` | smc | Reduction payload (CONTEXT §6.1). 7 fields, constant size. |
| `ParticleTransfer` | config | Cross-shard resampling DTO: params + opaque `world_state` bytes. |
| `MeasurementModel` (Protocol) | config | User-replaceable likelihood. Default `GaussianWrenchLikelihood`. |
| `SceneConfig`, `InferenceConfig` | config | Frozen domain + algorithm config (CONTEXT §8.1). |
| `StepMetrics`, `ShardMetrics` | config | Observability records (CONTEXT §13.1). |
| `BaseRobot` / `MujocoRobot` / `RealRobot` | robots | Unified Franka FR3 interface. Real backend lazy-loads rclpy. |
| `SensorTriggerDetector` | sensor_trigger | Gates inference start on wrench-threshold crossing. |
| `MujocoPoseIK` / `solve_IKProblem` | kinematics | SDLS Jacobian IK for trajectory generation. |

---

## 9. PF Math (`smc.py`) — Pure Functions

| Function | Purpose |
|---|---|
| `log_sum_exp_stable(log_v, mask)` | Stable LSE on valid particles only. |
| `normalise_weights(log_w, mask)` | Returns normalised weights + log-norm. f64. |
| `compute_ess(log_w, mask)` | ESS = 1 / Σ wᵢ². |
| `compute_posterior_moments(params, w, mask)` | Weighted mean + variance. |
| `aggregate_summaries([ShardSummary])` | Two-level LSE: combine shard maxes + sum_exp into global ESS, log-norm, μ, σ². |
| `should_resample(ess, ratio, n)` | ess < ratio·n. |
| `systematic_resample(w, n, seed)` | Deterministic given seed. |
| `partition_resampling_by_shard(idx, ranges)` | Splits global indices into local + cross-shard transfers. |
| `sanitise_log_weights` | Replace invalid with −∞. |

`coordination.py` glues `aggregate_summaries + should_resample` and exposes `compute_resampling_indices`. Same module reused by both backends.

---

## 10. Backends

### Local (`InProcessInferenceBackend`)
- One Python process, dict of `Shard`. Sequential per-step iteration. Default. No infra deps.
- Drives the 3-phase resampling: snapshot weights → systematic resample → materialise transfers + apply.

### Ray (`DistributedInferenceBackend`)
- Shard = Ray actor (`_get_ray_shard_worker_actor`). Coordinator = Ray actor (`_get_ray_coordinator_actor`). 
- Reduction = `ray.get([actor.step.remote(...)])` → list of `ShardSummary` (constant size payload).
- Cross-shard resampling: actor-to-actor `ParticleTransfer` materialisation, applied via `actor.resample.remote`.
- Worker liveness: `worker_timeout_ms` enforced via Ray future timeout; 3-strike policy → `WorkerStatus.DEAD`.

Selected by `InferenceConfig.execution_backend`. Ray module lazy-imported (optional dep `simbay[ray]`).

---

## 11. Memory + Numerical Contracts (enforced)

- Shard memory: `n × (n_params·4 + state_size·4 + 8 + 1 + obs_dim·4)` bytes (`ShardState.memory_bytes`).
- `ShardState.assert_particle_count()` checks shape + dtype every init/resample.
- `apply_validity_mask` must precede likelihood (enforced by pipeline ordering in `run_step`).
- log-weights = float64 (CONTEXT §7.2).
- Reduction payload restricted to `ShardSummary` fields. No bulk device→host per step.
- Determinism: `run_seed` controls prior, resample, obs noise. Non-bitwise across GPU runs by design.

---

## 12. Observability

- `observability.py`: OTel tracing (`@trace_method`, `traced_timing`, `span`), Prometheus metrics server (`start_metrics_server`).
- `step` counter = global correlation ID; injected into every log + span + metric (CONTEXT §13.2).
- `logger.py`: `JsonFormatter` for structured machine-parseable records.
- Per-run outputs (built by `_build_result`): posterior, particle history, particle world history (optional), sensor-trigger metadata, health.

---

## 13. Where the architectural rules live in code

| Rule | Enforcement site |
|---|---|
| 7-stage pipeline order | `pipeline.run_step` |
| Mask before likelihood | `ShardState.apply_validity_mask` then `evaluate_likelihood` |
| Constant-size reduction | `ShardSummary` dataclass + `summarise_shard_state` |
| Two sync points | `InferenceBackend.run_filter_step` shape (gather summaries → optionally scatter resample) |
| Worker liveness | `Shard.record_timeout / record_success`, `runtime` timeout check |
| Particle count invariant | `ShardState.assert_particle_count` after init + resample |
| All-invalid FATAL | `AllParticlesInvalidError` raised in `InProcessInferenceBackend.run_filter_step` |
| Layer separation | `pipeline` never imports `runtime`; `coordination` is pure; `Simulator` ABC is the only L3↔L2 contract |

---

## 14. Extensibility (CONTEXT §16)

Replaceable: `MeasurementModel` (Protocol), `prior_sampler` (callable on `InferenceConfig`), `Simulator` (subclass + factory), `BaseRobot` (subclass).

Not replaceable: weight normalisation, ESS, systematic resample, distributed coordination (system internals).
