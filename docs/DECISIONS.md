# Decisions

## 2026-06-12

Change: Rewrote `pysimbay` around explicit robot, simulation, particle-filter execution, and user-problem layers. The core runtime now exposes generic `Simulation`, `ParticleFilterWorker`, `ParticleFilterRegularized`, `DistributedParticleFilter`, `ParticleEstimation`, and problem/model interfaces, while mass and 2D position implementations moved to `pysimbay.examples`.

Reason: The previous runtime mixed public API composition, MuJoCo backend ownership, Ray placement, and problem-specific inference classes such as distributed mass filtering. That made lower layers depend on concrete problem semantics and prevented local and distributed execution from sharing the same conceptual worker.

Tradeoffs: This is a breaking API cleanup. Existing imports for problem-specific core runtime classes and the old facade-style `ParticleFilter(...)` constructor are removed, so demos and downstream users must pass a `problem` explicitly to `run_estimation()` or `build_filter()`.

Future Considerations: Keep Ray isolated to distributed execution, keep simulation backends problem-agnostic, and add new estimable parameters as example/user `ProblemAdapter`, `BaseMotionModel`, and `BaseMeasurementModel` implementations rather than new runtime filter classes.

## 2026-05-02

Change: Moved inference step-log throttling to `inference.observability`, exposed shard particle and parameter counts through `ShardWorker`/`WorkerHandle` properties, and made `SceneConfig` carry scene object properties plus robot home joint positions for simulator initialisation.

Reason: Controller and infrastructure code should not import worker-layer helpers for observability, nor reach through worker internals for shard metadata. Simulation backends also need scene-specific robot/object inputs from the scene config instead of hard-coded settings.

Tradeoffs: `SceneConfig` now has more domain fields, but they are stable scene inputs with defaults preserving existing callers.

Future Considerations: If multiple scene families emerge, move scene construction into explicit scene plugins while keeping runtime simulators dependent only on `SceneConfig`.

## 2026-05-01

Change: Removed `ValidityChecker` as an injected dependency. `ShardWorker.step()` now performs the finite predicted-observation check directly after simulation and before likelihood evaluation.

Reason: There is only one validity rule: particles with non-finite predicted observations are invalid. Passing a dedicated object through `main.py`, `InferenceSession`, local runtime, and Ray runtime made a fixed pipeline stage look configurable when it is core inference logic.

Tradeoffs: Callers can no longer substitute validity behavior through constructor injection. If a future experiment needs a different validity rule, it should first prove that the rule is domain-specific rather than simulation hygiene.

Future Considerations: Keep validation local to the shard pipeline unless there are multiple real backend-specific implementations. If device-resident checks become necessary, move the finite check into the simulator/device boundary without reintroducing session-level injection.

## 2026-04-30

Change: Collapsed `InferenceSession` into a thin facade and moved the step/replay/result/robot helper logic to module-level functions in `session.py`.

Reason: The class was carrying too much procedural logic for one object. Moving the implementation out keeps the public API in one place while making the control flow easier to read and trim.

Tradeoffs: The module now owns more top-level helpers. That is acceptable because the helpers are private, explicit, and easier to delete or test in isolation than nested class methods.

Future Considerations: Keep the class thin. If more orchestration logic appears, push it into module-level helpers first, not back into the class body.

## 2026-04-30

Change: Removed the parameter-to-measurement-model factory map. `InferenceSession` now creates `LikelihoodEvaluator(GaussianWrenchLikelihood())` directly when no explicit evaluator is supplied, and `SceneConfig` no longer accepts a measurement-model hook.

Reason: Every factory entry pointed to the same default likelihood, so the map implied parameter-specific behavior that did not exist. Keeping the default path direct makes the runtime behavior obvious and removes a stale extension point from scene configuration.

Tradeoffs: Custom likelihoods now enter through the explicit `likelihood_evaluator` constructor argument rather than `SceneConfig`. Callers that used `SceneConfig(measurement_model=...)` must wrap their model in `LikelihoodEvaluator`.

Future Considerations: Reintroduce parameter-specific likelihood selection only if different estimable parameters require materially different default observation models.

## 2026-04-30

Change: Removed the shard summary reducer as an injectable feature. `ShardWorker` now builds the exact constant-size `ShardSummary` payload directly after likelihood evaluation, and runtime/session initialisation no longer accepts or forwards a reducer dependency.

Reason: The summary payload is a core transport contract, not a swappable strategy. Keeping a reducer abstraction made the shard pipeline look more configurable than it is, while every current backend needs the same minimal log-weight, validity-count, and posterior-moment data.

Tradeoffs: Downstream callers that passed `NumpyShardReducer` must remove that argument. The worker still performs the local arithmetic needed to produce the smallest exact `ShardSummary`; it only removes the separate reducer component.

Future Considerations: If GPU-resident shard state becomes real device memory rather than numpy-backed state, move this summary construction behind a device-specific kernel boundary without reintroducing a session-level reducer dependency.

## 2026-04-29

Change: Removed thin inference classes and speculative interfaces from the SMC runtime. `ValidityChecker`, `ShardReducer`, `WeightAggregator`, and `ResamplingCoordinator` became plain functions. `ParticleSimulator`, `ParameterAccessor`, `PriorSampler`, and `ShardMetrics` were removed.

Reason: These classes had no meaningful independent lifecycle or polymorphism. Keeping them forced maintainers to jump across files to understand one inference tick. Plain functions keep PF validation, reduction, aggregation, and resampling logic explicit at the call site.

Tradeoffs: Public imports for removed classes are no longer available. Existing tests and downstream callers that instantiate those classes must be updated to call the simplified `InferenceSession` constructor and helper functions.

Future Considerations: Reintroduce an abstraction only when there are at least two real implementations with different behavior. Keep simulator, robot, and IK boundaries as classes because they own real stateful resources and hardware/backend variation.
