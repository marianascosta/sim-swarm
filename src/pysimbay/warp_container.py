"""
MujocoWarpSimulation
==================

A drop-in replacement for ``RobotContainer`` that batches all particle worlds
into a single MuJoCo Warp simulation.

Design rationale
----------------
The CPU container holds ``num_particles`` independent ``MujocoRobot`` objects
and iterates over them in a Python ``for`` loop. That pattern does not survive
the move to Warp: the whole point of ``mjw.put_data(..., nworld=N)`` is that
**one** ``Data`` object holds all N worlds and **one** ``mjw.step`` advances
them in parallel on the GPU.

So this container holds a single :class:`MujocoWarpRobot` configured with
``nworld=num_particles`` and exposes native MuJoCo/Warp handles. Domain-specific
metadata such as body, joint, and sensor addresses belongs in the model that
uses it, resolved from ``container.model``.

What it deliberately does **not** expose
----------------------------------------
The ``robots: list`` field is gone. Code that used to iterate
``for robot in container.robots`` must be ported to operate on the batched
arrays held by ``container.warp_robot`` (one tensor of shape ``(nworld, ...)``
rather than N independent objects). That is the whole speedup.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
from typing import Any

from pysimbay.robots.warp_mujoco_robot import MujocoWarpRobot
from pysimbay.tracing import trace_methods


@trace_methods
@dataclass
class MujocoWarpSimulation:
    """Single-batched-world counterpart to :class:`RobotContainer`"""

    num_particles: int
    props: dict[str, Any]
    dt: float
    xml_path: str | None = None
    nconmax: int | None = None
    njmax: int | None = None
    nccdmax: int | None = None
    naccdmax: int | None = None
    ccd_iterations: int | None = None
    device: str | None = None

    warp_robot: MujocoWarpRobot = field(init=False)

    def __post_init__(self) -> None:
        if self.num_particles < 1:
            raise ValueError(
                f"num_particles must be >= 1, got {self.num_particles}. "
                "A batched container with zero worlds has nothing to simulate."
            )

        self.warp_robot = MujocoWarpRobot(
            xml_path=self.xml_path,
            object_properties=self.props,
            dt=self.dt,
            nworld=self.num_particles,
            world_id=0,
            nconmax=self.nconmax,
            njmax=self.njmax,
            nccdmax=self.nccdmax,
            naccdmax=self.naccdmax,
            ccd_iterations=self.ccd_iterations,
            device=self.device,
        )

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

    def forward(self) -> None:
        self.warp_robot.forward()

    def mark_host_dirty(self) -> None:
        self.warp_robot.mark_host_dirty()


    @property
    def robots(self) -> list[MujocoWarpRobot]:
        """Compatibility shim. Returns ``[self.warp_robot]``.

        Iterating ``container.robots`` will visit the **batched** robot once.
        Any code that depended on visiting N independent robots must be ported
        to operate on batched tensors instead. Treat this as a migration aid,
        not a permanent surface.
        """
        return [self.warp_robot]
