"""Franka FR3v2 forward/inverse kinematics. Ported from Simbay master.

Unlike the master version (hardcoded model path), the model is configurable so
this lives in the library: call ``FrankaKinematics.configure(xml_path, ee_site)``
once before ``inverse``/``forward``. The model should be the fixed-base arm
(no free-joint object) so nq == nv and IK is well posed."""
from __future__ import annotations

import numpy as np

from pysimbay.kinematics.ik import MujocoPoseIK, StepMethods, solve_IKProblem


class FrankaKinematics:
    _model = None
    _data = None
    _solver = None
    _xml: str | None = None
    _ee_site = "gripper"

    @classmethod
    def configure(cls, xml_path: str, ee_site: str = "gripper") -> None:
        cls._xml = xml_path
        cls._ee_site = ee_site
        cls._model = None  # force re-init on next use

    @classmethod
    def _initialize(cls) -> None:
        if cls._model is not None:
            return
        if cls._xml is None:
            raise RuntimeError("call FrankaKinematics.configure(xml_path) first")
        from pysimbay.utils.mujoco_utils import load_mujoco_model
        cls._model, cls._data = load_mujoco_model(cls._xml)
        cls._solver = MujocoPoseIK(cls._model, cls._data, cls._ee_site, StepMethods.SDLS)

    @classmethod
    def inverse(cls, start_joints, target_pos, target_quat,
                step_method=StepMethods.SDLS, tolerance=1e-6, max_iterations=500) -> np.ndarray:
        cls._initialize()
        cls._solver.step_method = step_method
        target_pose = np.concatenate([np.asarray(target_pos, float), np.asarray(target_quat, float)])
        return solve_IKProblem(cls._solver, np.asarray(start_joints, float),
                               target_pose, tol=tolerance, max_iter=max_iterations)

    @classmethod
    def forward(cls, joints) -> tuple[np.ndarray, np.ndarray]:
        import mujoco
        cls._initialize()
        cls._data.qpos[:7] = np.asarray(joints, float)[:7]
        mujoco.mj_kinematics(cls._model, cls._data)
        site_id = mujoco.mj_name2id(cls._model, mujoco.mjtObj.mjOBJ_SITE, cls._ee_site)
        pos = cls._data.site_xpos[site_id].copy()
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, cls._data.site_xmat[site_id])
        return pos, quat

    @staticmethod
    def is_reachable(target_pos: np.ndarray, base_pos: np.ndarray = np.zeros(3)) -> bool:
        MAX_REACH, MIN_REACH, MIN_Z = 0.85, 0.15, 0.0
        if target_pos[2] < MIN_Z:
            return False
        dist = float(np.linalg.norm(target_pos - base_pos))
        return MIN_REACH <= dist <= MAX_REACH
