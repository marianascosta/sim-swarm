from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np


@dataclass(frozen=True)
class Scene:
    model: str | None = None
    object_props: dict[str, Any] = field(default_factory=dict)
    dt: float | None = None
    object_body: str = "object"
    force_sensor: str = "hand_force"
    torque_sensor: str = "hand_torque"
    ee_site: str = "pinch_site"


@dataclass(frozen=True)
class Backend:
    particles: int = 1000
    execution: Literal["auto", "local", "distributed"] = "auto"
    physics: Literal["none", "cpu", "warp"] = "warp"
    device: str | None = None
    particles_per_actor: int | None = None
    ray_address: str | None = None
    gpus_per_actor: float | None = None
    cpus_per_actor: float | None = None
    runtime_env: dict[str, Any] | None = None
    nconmax: int | None = None
    njmax: int | None = None
    nccdmax: int | None = None
    naccdmax: int | None = None
    ccd_iterations: int | None = None


@dataclass(frozen=True)
class Step:
    control: dict[str, Any]
    observation: dict[str, Any] | None = None
    state: dict[str, Any] | None = None


@dataclass(frozen=True)
class Result:
    estimate: Any
    particles: np.ndarray
    weights: np.ndarray
    history: dict[str, list[np.ndarray]]
    metrics: Any | None = None
    resources: dict[str, Any] | None = None
