from __future__ import annotations

from typing import Any

import numpy as np

from pysimbay.robot.warp import WarpRobot
from pysimbay.simulation.base import Simulation


class WarpSimulation(Simulation):

    def __init__(
        self,
        *,
        num_worlds: int,
        props: dict[str, Any],
        dt: float,
        xml_path: str | None,
        object_body_name: str = "object",
        force_sensor_name: str = "hand_force",
        torque_sensor_name: str = "hand_torque",
        ee_site_name: str = "pinch_site",
        nconmax: int | None = None,
        njmax: int | None = None,
        nccdmax: int | None = None,
        naccdmax: int | None = None,
        ccd_iterations: int | None = None,
        device: str | None = None,
    ) -> None:
        if num_worlds < 1:
            raise ValueError(f"num_worlds must be >= 1, got {num_worlds}")
        self._num_worlds = int(num_worlds)
        self.props = dict(props)
        self.dt = float(dt)
        self.headless = True
        self.warp_robot = WarpRobot(
            xml_path=xml_path,
            object_properties=props,
            object_body_name=object_body_name,
            force_sensor_name=force_sensor_name,
            torque_sensor_name=torque_sensor_name,
            ee_site_name=ee_site_name,
            dt=dt,
            nworld=num_worlds,
            world_id=0,
            nconmax=nconmax,
            njmax=njmax,
            nccdmax=nccdmax,
            naccdmax=naccdmax,
            ccd_iterations=ccd_iterations,
            device=device,
        )

    @property
    def num_worlds(self) -> int:
        return self._num_worlds

    @property
    def model(self) -> Any:
        return self.warp_robot.model

    @property
    def data(self) -> Any:
        return self.warp_robot.data

    @property
    def warp_model(self) -> Any:
        return self.warp_robot.warp_model

    @property
    def warp_data(self) -> Any:
        return self.warp_robot.warp_data

    def reset(self, initial_state: dict[str, Any] | None = None) -> None:
        if initial_state is not None:
            self.set_state(initial_state)
        self.warp_robot.forward()

    def apply_control(self, control: dict[str, Any]) -> None:
        self.warp_robot.apply_control(control)

    def step(self, n_steps: int = 1) -> None:
        self.warp_robot.step(n_steps)

    def get_observation(self) -> dict[str, Any]:
        return {
            "force": self._batched_sensor("force"),
            "torque": self._batched_sensor("torque"),
            "state": self.get_state(),
        }

    def get_robot(self, world_index: int = 0) -> WarpRobot:
        if not 0 <= int(world_index) < self._num_worlds:
            raise IndexError(f"world_index {world_index} outside [0, {self._num_worlds})")
        self.warp_robot.world_id = int(world_index)
        return self.warp_robot

    def get_state(self) -> dict[str, Any]:
        self.warp_robot.sync_host()
        return {
            "qpos": self.warp_robot.data.qpos.copy(),
            "qvel": self.warp_robot.data.qvel.copy(),
            "ctrl": self.warp_robot.data.ctrl.copy(),
        }

    def set_state(self, state: dict[str, Any]) -> None:
        self.warp_robot.set_state(state)

    def reorder_state(self, ancestry: Any) -> None:
        ancestry = np.asarray(ancestry, dtype=int)
        if ancestry.shape[0] != self._num_worlds:
            raise ValueError(
                f"ancestry length {ancestry.shape[0]} != num_worlds {self._num_worlds}"
            )
        self.warp_robot.reorder_worlds(ancestry)

    def set_body_masses(self, body_name: str, masses: np.ndarray) -> None:
        self.warp_robot.set_body_masses_from_particles(body_name, masses)

    def _batched_sensor(self, kind: str) -> np.ndarray:
        robot = self.warp_robot
        address = robot.force_address if kind == "force" else robot.torque_address
        if address is None:
            return np.zeros((self._num_worlds, 3), dtype=float)
        sensor_data = self.warp_data.sensordata.numpy()
        raw = np.asarray(sensor_data[:, int(address): int(address) + 3], dtype=float)
        if robot.ee_site_id == -1:
            return raw
        site_xmat = self.warp_data.site_xmat.numpy()
        sid = robot.ee_site_id
        site_rots = site_xmat[:, sid]  # (nworld, 3, 3)
        return -np.einsum('nij,nj->ni', site_rots, raw)
