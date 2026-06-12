  # Simbay Online Closed-Loop Estimation Plan

  ## Summary

  Refactor Simbay into a small distributed SMC package for online physical parameter estimation from live wrench feedback. The package must run as a closed loop: sense,
  predict, simulate particles, score, aggregate, resample, repeat. The coordinator is independent from particle workers and owns all global decisions. The simulation strategy
  is explicit: one interface, two implementations (MuJoCo, MuJoCo Warp).

  ## Expected Project Structure

  src/simbay/
  ├── main.py                    # composition root / example runtime
  ├── settings.py                # env/config constants only
  ├── observability/
  │   ├── logging.py             # structured logs
  │   ├── tracing.py             # spans
  │   └── metrics.py             # runtime metrics
  ├── planning/
  │   ├── models.py              # IK/trajectory data
  │   ├── services.py            # trajectory orchestration
  │   └── ik.py                  # Franka IK implementation
  ├── control/
  │   ├── models.py              # control command + sensor observation types
  │   ├── interfaces.py          # control/source contracts
  │   ├── services.py            # command/observation loop helpers
  │   └── adapters/
  │       └── mujoco.py          # MuJoCo control surrogate
  ├── inference/
  │   ├── models.py              # particle summaries, decisions, results
  │   ├── interfaces.py          # coordinator/worker contracts
  │   ├── services.py            # session + coordinator
  │   ├── workers.py             # particle worker orchestration
  │   └── math.py                # vendored inference math
  ├── simulation/
  │   ├── models.py              # particle state, shard state
  │   ├── interfaces.py          # simulator strategy contract
  │   ├── services.py            # shard pipeline logic
  │   └── adapters/
  │       ├── mujoco.py          # CPU particle backend
  │       └── warp.py            # GPU particle backend
  └── assets/

  ## Public API

  Keep the public surface minimal:

  - InferenceSession
  - Coordinator
  - ParticleWorker
  - ControlSource
  - ParticleSimulator
  - SceneConfig
  - RuntimeConfig
  - ControlInput
  - Observation
  - ShardSummary
  - ResamplingPlan
  - SessionResult

  Recommended usage:

  session = InferenceSession(
      scene=scene,
      config=config,
      control_source=control_source,
      particle_simulator=particle_simulator,
  )

  session.bind()
  session.start()
  result = session.run_forever()
  session.stop()

  ## Explicit Online Closed-Loop Data Flow

  1. Sensor source emits observation z_t
  2. Control source produces control input u_t from the live loop
  3. Session broadcasts (u_t, z_t) to all particle workers
  4. Each worker:
     - predict() using u_t
     - simulate() particle shard
     - validate() predicted wrench ẑ_i
     - score() likelihood against z_t
     - build the minimal shard summary payload
  5. Coordinator collects shard summaries
  6. Coordinator aggregates global ESS, posterior mean, posterior variance
  7. Coordinator decides:
     - continue
     - resample
     - stop
  8. If resample:
     - coordinator plans resampling
     - workers apply resampling to local particle state
  9. Observability records step metrics and trace context
  10. Loop repeats with the next sensor reading

  ## Layer Dependencies

  main
    ├─ observability
    ├─ planning
    ├─ control
    ├─ inference
    └─ simulation

  planning
    ├─ settings
    └─ observability

  control
    ├─ planning
    ├─ settings
    └─ observability

  simulation
    ├─ settings
    └─ observability

  inference
    ├─ control.interfaces
    ├─ simulation.interfaces
    ├─ planning
    ├─ settings
    ├─ observability
    └─ inference.math

  observability
    └─ settings

  ## Strategy Pattern

  The strategy pattern lives in simulation/interfaces.py:

  - ParticleSimulator is the contract.
  - MuJoCoParticleSimulator is the CPU strategy.
  - WarpParticleSimulator is the GPU strategy.
  - The session chooses one strategy explicitly at construction time.
  - The coordinator and workers depend only on the contract, never on concrete backends.

  ## Responsibilities

  - inference/services.py: closed-loop session lifecycle, broadcast/collect/aggregate/decide/resample
  - inference/workers.py: per-shard particle pipeline only
  - inference/math.py: pure weight math, ESS, resampling, posterior moments
  - simulation/: particle state execution and backend-specific physics
  - control/: live sensor input and command output
  - planning/: narrow IK/trajectory support when required by the control source
  - observability/: logs, tracing, and metrics only

  ## Assumptions

  - The package is for online parameter estimation, not offline replay.
  - The loop is continuous and sensor-driven.
  - The coordinator is independent of workers.
  - MuJoCo and MuJoCo Warp remain supported through the same simulator strategy interface.
  - Observability remains a supported part of the runtime, not optional scaffolding.
