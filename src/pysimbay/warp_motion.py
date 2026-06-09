"""
PositionMotionModel
=======================

Batched counterpart to :class:`PositionMotionModel`. Replaces the Python
``for robot in container.robots`` loop with vectorised writes to the
``(nworld, ...)`` Warp arrays plus a single ``mjw.step`` call.

Two state-write operations are exposed:

``propagate``
    Called every filter step with the *real* arm command. Broadcasts the
    command into all ``nworld`` worlds' ``ctrl`` arrays and advances the
    simulation by one step.

``change_internal_state``
    Called on filter init and after resampling. Writes the per-particle
    object pose (X, Y, optional θ) into the batched ``qpos`` array, zeroes
    the object's batched ``qvel``, and pushes the real arm pose into every
    world's arm slots. This is the "teleport the block to where this particle
    thinks it is" operation.

Why a Warp kernel for the qpos write
------------------------------------
The CPU model iterates N times and writes ``robot.data.qpos[...] = ...``.
On the GPU side, ``data.qpos`` is a single ``wp.array`` of shape
``(nworld, nq)``. We could ``wp.copy`` from a host buffer every step, but
the X/Y/θ slots are at fixed offsets — writing them with a small
``wp.kernel`` avoids constructing a full ``(nworld, nq)`` host tile when we
only want to overwrite a few columns.
"""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np
import warp as wp

from pysimbay.estimation.motion import BaseMotionModel
from pysimbay.tracing import trace_methods
from pysimbay.warp_container import MujocoWarpSimulation




@wp.kernel
def _write_xy_kernel(
    qpos: wp.array2d(dtype=wp.float32),
    particles: wp.array2d(dtype=wp.float32),
    qpos_adr: int,
) -> None:
    """For each world i, write particles[i, 0:2] into qpos[i, qpos_adr:qpos_adr+2]."""
    i = wp.tid()
    qpos[i, qpos_adr + 0] = particles[i, 0]
    qpos[i, qpos_adr + 1] = particles[i, 1]


@wp.kernel
def _write_xy_theta_kernel(
    qpos: wp.array2d(dtype=wp.float32),
    particles: wp.array2d(dtype=wp.float32),
    qpos_adr: int,
) -> None:
    """For each world i, write X, Y and θ-as-quaternion (Z-axis rotation) into qpos.

    Quaternion layout in MuJoCo is [qw, qx, qy, qz], stored at offsets
    qpos_adr+3 .. qpos_adr+6 for a free joint (X, Y, Z at +0, +1, +2).
    """
    i = wp.tid()
    x = particles[i, 0]
    y = particles[i, 1]
    theta = particles[i, 2]

    qpos[i, qpos_adr + 0] = x
    qpos[i, qpos_adr + 1] = y
    half = theta * float(0.5)
    qpos[i, qpos_adr + 3] = wp.cos(half)
    qpos[i, qpos_adr + 4] = float(0.0)
    qpos[i, qpos_adr + 5] = float(0.0)
    qpos[i, qpos_adr + 6] = wp.sin(half)


@wp.kernel
def _zero_obj_qvel_kernel(
    qvel: wp.array2d(dtype=wp.float32),
    dof_adr: int,
    dof_count: int,
) -> None:
    """Zero the object's velocity DOFs across all worlds (so it doesn't drift)."""
    i = wp.tid()
    for k in range(dof_count):
        qvel[i, dof_adr + k] = float(0.0)


@wp.kernel
def _broadcast_arm_qpos_kernel(
    qpos: wp.array2d(dtype=wp.float32),
    arm_qpos: wp.array(dtype=wp.float32),
    arm_dof: int,
) -> None:
    """For each world i, copy arm_qpos[0:arm_dof] into qpos[i, 0:arm_dof]."""
    i = wp.tid()
    for k in range(arm_dof):
        qpos[i, k] = arm_qpos[k]


@wp.kernel
def _broadcast_arm_qvel_kernel(
    qvel: wp.array2d(dtype=wp.float32),
    arm_qvel: wp.array(dtype=wp.float32),
    arm_dof: int,
) -> None:
    i = wp.tid()
    for k in range(arm_dof):
        qvel[i, k] = arm_qvel[k]




@trace_methods
class PositionMotionModel(BaseMotionModel):
    """Batched position-based motion model running on MuJoCo Warp.

    The particle state dimension determines which kernel writes the object
    pose. ``dim`` is detected from the first ``change_internal_state`` call:

    - ``dim == 2`` → write X and Y; leave object orientation at the model
      default (this matches the CPU model's behaviour).
    - ``dim == 3`` → write X, Y, and θ (encoded as a Z-axis quaternion).

    ``dim == 1`` is intentionally not supported here. The CPU model handled
    it by writing only the Y slot; if you need that, add a third kernel —
    don't reuse the 2D one or you'll silently overwrite the X slot with
    garbage when ``particles`` is shape ``(N, 1)``.
    """

    SUPPORTED_DIMS = (2, 3)

    def __init__(
        self,
        container: MujocoWarpSimulation,
        *,
        object_body_name: str = "object",
        gripper_open_width: float = 0.08,
    ) -> None:
        self.container = container
        self.object_body_name = object_body_name
        self.gripper_open_width = gripper_open_width

        model = container.model
        body_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            object_body_name,
        )
        if body_id == -1:
            raise ValueError(f"Body {object_body_name!r} not found in the MuJoCo model")

        joint_id = int(model.body_jntadr[body_id])
        if joint_id == -1:
            raise ValueError(
                f"Body {object_body_name!r} has no joint attached. "
                "PositionMotionModel needs a free joint to teleport particles."
            )

        self.qpos_adr = int(model.jnt_qposadr[joint_id])
        self.dof_adr = int(model.jnt_dofadr[joint_id])

        self._arm_qpos_host: np.ndarray | None = None
        self._arm_qvel_host: np.ndarray | None = None

        self._arm_qpos_dev: wp.array | None = None
        self._arm_qvel_dev: wp.array | None = None

        self._particles_dev: wp.array | None = None
        self._particles_dev_shape: tuple[int, int] | None = None


    def propagate(self, particles: np.ndarray, control_input: dict) -> np.ndarray:
        """Apply the current arm command to every world, then step once."""
        qpos_cmd = np.asarray(control_input["joints"], dtype=np.float32)
        gripper_width = float(control_input["gripper"])

        self.container.warp_robot.move_gripper(gripper_width)
        self.container.warp_robot.move_joints(qpos_cmd)

        return particles

    def change_internal_state(
        self, particles: np.ndarray, real_state: dict
    ) -> None:
        """Teleport object poses to ``particles`` and arm to ``real_state``."""
        if particles.ndim != 2:
            raise ValueError(
                f"PositionMotionModel expects 2D particles of shape "
                f"(N, dim), got shape {particles.shape}. "
                "Reshape upstream — broadcasting a 1D array silently changes "
                "the kernel launch geometry."
            )

        n_worlds, dim = particles.shape
        if n_worlds != self.container.num_particles:
            raise ValueError(
                f"Particle count mismatch: container has "
                f"{self.container.num_particles} worlds but received "
                f"{n_worlds} particles. The batched Data object cannot be "
                "resized after construction."
            )
        if dim not in self.SUPPORTED_DIMS:
            raise ValueError(
                f"Unsupported particle dimension {dim}. "
                f"PositionMotionModel supports {self.SUPPORTED_DIMS}; "
                "see class docstring for why 1D is rejected."
            )

        particles_f32 = np.ascontiguousarray(particles, dtype=np.float32)
        self._ensure_particles_dev(particles_f32)

        warp_data = self.container.warp_data
        qpos_adr = self.qpos_adr
        dof_adr = self.dof_adr

        if dim == 2:
            wp.launch(
                kernel=_write_xy_kernel,
                dim=n_worlds,
                inputs=[warp_data.qpos, self._particles_dev, qpos_adr],
            )
        else:
            wp.launch(
                kernel=_write_xy_theta_kernel,
                dim=n_worlds,
                inputs=[warp_data.qpos, self._particles_dev, qpos_adr],
            )

        wp.launch(
            kernel=_zero_obj_qvel_kernel,
            dim=n_worlds,
            inputs=[warp_data.qvel, dof_adr, 6],
        )

        if real_state is not None:
            arm_qpos = np.asarray(real_state.get("qpos", []), dtype=np.float32)
            arm_qvel = np.asarray(real_state.get("qvel", []), dtype=np.float32)

            arm_dof_qpos = min(len(arm_qpos), self.qpos_adr)
            arm_dof_qvel = min(len(arm_qvel), self.dof_adr)

            if arm_dof_qpos > 0:
                self._upload_arm_qpos(arm_qpos[:arm_dof_qpos])
                wp.launch(
                    kernel=_broadcast_arm_qpos_kernel,
                    dim=n_worlds,
                    inputs=[warp_data.qpos, self._arm_qpos_dev, arm_dof_qpos],
                )

            if arm_dof_qvel > 0:
                self._upload_arm_qvel(arm_qvel[:arm_dof_qvel])
                wp.launch(
                    kernel=_broadcast_arm_qvel_kernel,
                    dim=n_worlds,
                    inputs=[warp_data.qvel, self._arm_qvel_dev, arm_dof_qvel],
                )

        self.container.forward()


    def _ensure_particles_dev(self, particles_f32: np.ndarray) -> None:
        """Allocate or refill the device-side particle buffer."""
        shape = particles_f32.shape
        if self._particles_dev is None or self._particles_dev_shape != shape:
            kwargs: dict[str, Any] = {"dtype": wp.float32}
            if self.container.device is not None:
                kwargs["device"] = self.container.device
            self._particles_dev = wp.array(particles_f32, **kwargs)
            self._particles_dev_shape = shape
        else:
            kwargs = {"dtype": wp.float32}
            if self.container.device is not None:
                kwargs["device"] = self.container.device
            src = wp.array(particles_f32, **kwargs)
            wp.copy(self._particles_dev, src)

    def _upload_arm_qpos(self, arm_qpos: np.ndarray) -> None:
        kwargs: dict[str, Any] = {"dtype": wp.float32}
        if self.container.device is not None:
            kwargs["device"] = self.container.device
        if self._arm_qpos_dev is None or self._arm_qpos_dev.shape[0] != arm_qpos.shape[0]:
            self._arm_qpos_dev = wp.array(arm_qpos, **kwargs)
        else:
            src = wp.array(arm_qpos, **kwargs)
            wp.copy(self._arm_qpos_dev, src)

    def _upload_arm_qvel(self, arm_qvel: np.ndarray) -> None:
        kwargs: dict[str, Any] = {"dtype": wp.float32}
        if self.container.device is not None:
            kwargs["device"] = self.container.device
        if self._arm_qvel_dev is None or self._arm_qvel_dev.shape[0] != arm_qvel.shape[0]:
            self._arm_qvel_dev = wp.array(arm_qvel, **kwargs)
        else:
            src = wp.array(arm_qvel, **kwargs)
            wp.copy(self._arm_qvel_dev, src)
