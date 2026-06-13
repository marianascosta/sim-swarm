from __future__ import annotations

from typing import Any

from pysimbay.types import Backend, Scene


def build_simulation(
    *,
    scene: Scene,
    backend: Backend,
    num_worlds: int,
) -> Any:
    if backend.physics == "none":
        from pysimbay.simulation.null import NullSimulation
        return NullSimulation(num_worlds)
    dt = _resolve_dt(scene)
    if backend.physics == "cpu":
        from pysimbay.simulation.mujoco import MujocoSimulation
        return MujocoSimulation(
            num_worlds=num_worlds,
            props=scene.object_props,
            dt=dt,
            xml_path=scene.model,
            object_body_name=scene.object_body,
            force_sensor_name=scene.force_sensor,
            torque_sensor_name=scene.torque_sensor,
            ee_site_name=scene.ee_site,
        )
    if backend.physics == "warp":
        from pysimbay.simulation.warp import WarpSimulation
        return WarpSimulation(
            num_worlds=num_worlds,
            props=scene.object_props,
            dt=dt,
            xml_path=scene.model,
            object_body_name=scene.object_body,
            force_sensor_name=scene.force_sensor,
            torque_sensor_name=scene.torque_sensor,
            ee_site_name=scene.ee_site,
            nconmax=backend.nconmax,
            njmax=backend.njmax,
            nccdmax=backend.nccdmax,
            naccdmax=backend.naccdmax,
            ccd_iterations=backend.ccd_iterations,
            device=backend.device,
        )
    raise ValueError(f"unsupported physics backend: {backend.physics!r}")


def _resolve_dt(scene: Scene) -> float:
    if scene.dt is None:
        raise ValueError("scene.dt is required to construct a simulation backend")
    return float(scene.dt)
