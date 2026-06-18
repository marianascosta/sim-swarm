"""Generic iterative IK: problem interface, numerical step strategies, MuJoCo
pose problem, and the solver loop. Ported from the Simbay master branch.

Driver-side only (imports mujoco at call time). Workers never import this."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

import numpy as np


class IKProblem(ABC):
    @abstractmethod
    def get_s(self, theta: np.ndarray) -> np.ndarray: ...
    @abstractmethod
    def get_e(self, s: np.ndarray, t: np.ndarray) -> np.ndarray: ...
    @abstractmethod
    def get_jacobian(self, s: np.ndarray, theta: np.ndarray) -> np.ndarray: ...
    @abstractmethod
    def step(self, J: np.ndarray, e: np.ndarray) -> np.ndarray: ...
    @abstractmethod
    def clamp_to_limits(self, theta: np.ndarray) -> np.ndarray: ...


class StepMethods:
    """Numerical IK step strategies (delta_theta from Jacobian + error)."""

    @staticmethod
    def jacobian_transpose(J: np.ndarray, e: np.ndarray) -> np.ndarray:
        jjte = J @ J.T @ e
        denom = np.dot(jjte, jjte)
        if denom < 1e-300:
            return np.zeros(J.shape[1])
        return (np.dot(e, jjte) / denom) * J.T @ e

    @staticmethod
    def pseudoinverse(J: np.ndarray, e: np.ndarray) -> np.ndarray:
        return np.linalg.pinv(J) @ e

    @staticmethod
    def DLS(J: np.ndarray, e: np.ndarray, damping_constant: float = 0.1) -> np.ndarray:
        n = J.shape[0]
        return J.T @ np.linalg.inv(J @ J.T + damping_constant ** 2 * np.identity(n)) @ e

    @staticmethod
    def SDLS(J: np.ndarray, e: np.ndarray, gamma_max: float = np.pi / 4, eps: float = 1e-6) -> np.ndarray:
        """Selectively Damped Least Squares (Buss & Kim 2005). Stable near
        singularities without manual damping tuning."""
        m, n = J.shape
        num_effectors = m // 3
        U, sigma, Vt = np.linalg.svd(J, full_matrices=False)
        V = Vt.T
        J_reshaped = J.reshape(num_effectors, 3, n)
        rho = np.linalg.norm(J_reshaped, axis=1)
        U_reshaped = U.reshape(num_effectors, 3, -1)
        N = np.sum(np.linalg.norm(U_reshaped, axis=1), axis=0)
        rho_sum = np.sum(rho, axis=0)
        M_unscaled = np.abs(V).T @ rho_sum

        phi = np.zeros(n)
        for i, s_i in enumerate(sigma):
            if s_i < eps:
                continue
            inv_sigma = 1.0 / s_i
            M_i = inv_sigma * M_unscaled[i]
            gamma_i = gamma_max if M_i < 1e-9 else min(1.0, N[i] / M_i) * gamma_max
            alpha_i = np.dot(e, U[:, i])
            w = inv_sigma * alpha_i * V[:, i]
            phi += StepMethods._clamp_max_abs(w, gamma_i)
        return StepMethods._clamp_max_abs(phi, gamma_max)

    @staticmethod
    def _clamp_max_abs(w: np.ndarray, d: float) -> np.ndarray:
        norm = np.max(np.abs(w))
        return w * (d / norm) if norm > d else w


class MujocoPoseIK(IKProblem):
    """6-DOF (position + orientation) IK for a single MuJoCo site."""

    def __init__(self, model, data, site_name: str, step_method: Callable) -> None:
        self.model = model
        self.data = data
        self.step_method = step_method
        try:
            self.site_id = model.site(site_name).id
        except KeyError:
            raise ValueError(f"Site {site_name!r} not found in model.")
        self.J = np.zeros((6, self.model.nv))
        self.jac_pos = self.J[:3, :]
        self.jac_rot = self.J[3:, :]

    def get_s(self, theta: np.ndarray) -> np.ndarray:
        import mujoco
        self.data.qpos[:] = theta
        mujoco.mj_forward(self.model, self.data)
        pos = self.data.site_xpos[self.site_id]
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, self.data.site_xmat[self.site_id])
        return np.concatenate([pos, quat])

    def get_e(self, s: np.ndarray, t: np.ndarray) -> np.ndarray:
        import mujoco
        curr_quat = np.ascontiguousarray(s[3:], dtype=np.float64)
        targ_quat = np.ascontiguousarray(t[3:], dtype=np.float64)
        e_pos = t[:3] - s[:3]
        e_rot_local = np.zeros(3, dtype=np.float64)
        mujoco.mju_subQuat(e_rot_local, targ_quat, curr_quat)
        R = self.data.site_xmat[self.site_id].reshape(3, 3)
        e_rot_global = np.zeros(3, dtype=np.float64)
        mujoco.mju_mulMatVec(e_rot_global, R, e_rot_local)
        return np.concatenate([e_pos, e_rot_global])

    def get_jacobian(self, s: np.ndarray, theta: np.ndarray) -> np.ndarray:
        import mujoco
        self.data.qpos[:] = theta
        mujoco.mj_forward(self.model, self.data)
        mujoco.mj_jacSite(self.model, self.data, self.jac_pos, self.jac_rot, self.site_id)
        return self.J

    def step(self, J: np.ndarray, e: np.ndarray) -> np.ndarray:
        return self.step_method(J, e)

    def clamp_to_limits(self, theta: np.ndarray) -> np.ndarray:
        for j in range(self.model.nv):
            if self.model.jnt_limited[j]:
                theta[j] = np.clip(theta[j], self.model.jnt_range[j, 0], self.model.jnt_range[j, 1])
        return theta


def solve_IKProblem(problem: IKProblem, theta: np.ndarray, t: np.ndarray,
                    tol: float = 1e-6, max_iter: int = 500) -> np.ndarray:
    theta = theta.copy()
    error = float("inf")
    for i in range(max_iter):
        s = problem.get_s(theta)
        e = problem.get_e(s, t)
        error = np.linalg.norm(e)
        if error < tol:
            return theta
        J = problem.get_jacobian(s, theta)
        theta += problem.step(J, e)
        theta = problem.clamp_to_limits(theta)
    return theta
