from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Sequence


@dataclass(frozen=True)
class BackendSettings:
    num_particles: int = 1000
    execution: Literal["auto", "local", "distributed"] = "auto"
    mujoco_backend: Literal["none", "cpu", "warp"] = "warp"
    ess_threshold: float = 0.5
    device: str | None = None
    particles_per_actor: int | None = None
    num_gpus_per_actor: float | None = None
    num_cpus_per_actor: float | None = None
    ray_address: str | None = None
    runtime_env: dict[str, Any] | None = None
    headless: bool = True

    nconmax: int | None = None
    njmax: int | None = None
    nccdmax: int | None = None
    naccdmax: int | None = None
    ccd_iterations: int | None = None


@dataclass(frozen=True)
class MujocoNames:
    object_body: str = "object"
    force_sensor: str = "hand_force"
    torque_sensor: str = "hand_torque"
    ee_site: str = "pinch_site"


@dataclass(frozen=True)
class ControlStep:
    control: dict[str, Any]
    observation: dict[str, Any] | None = None
    state: dict[str, Any] | None = None


@dataclass(frozen=True)
class Trajectory:
    steps: Sequence[ControlStep]

    @classmethod
    def from_controls(cls, controls: Sequence[dict[str, Any]]) -> "Trajectory":
        return cls([ControlStep(control=dict(control)) for control in controls])


@dataclass(frozen=True)
class SceneSpec:
    mujoco_model: str
    object_props: dict[str, Any]
    problem: Any
    dt: float | None = None
    names: MujocoNames = MujocoNames()
