from __future__ import annotations

from typing import Any, Protocol

from pysimbay.specs import ControlStep
from pysimbay.specs import SceneSpec


class ProblemAdapter(Protocol):
    def bounds(self) -> tuple[Any, Any]:
        ...

    def motion_model(self) -> Any:
        ...

    def measurement_model(self) -> Any:
        ...

    def initial_state(self, robot: Any) -> dict[str, Any]:
        ...

    def control(self, step: ControlStep) -> dict[str, Any]:
        ...

    def observe(self, robot: Any, step: ControlStep) -> dict[str, Any]:
        ...

    def should_sync_before_step(self) -> bool:
        ...


def build_problem_adapter(problem: Any, scene: SceneSpec) -> ProblemAdapter:
    build_adapter = getattr(problem, "build_adapter", None)
    if build_adapter is not None:
        return build_adapter(scene)

    required = (
        "bounds",
        "motion_model",
        "measurement_model",
        "initial_state",
        "control",
        "observe",
    )
    if all(hasattr(problem, name) for name in required):
        return problem

    raise TypeError(
        "scene.problem must define build_adapter(scene) or implement the "
        "ProblemAdapter interface"
    )
