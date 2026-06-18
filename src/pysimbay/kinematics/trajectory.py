"""Joint/Cartesian trajectory planning. Ported from Simbay master."""
from __future__ import annotations

import numpy as np

from pysimbay.kinematics.franka import FrankaKinematics


def plan_joints_trajectory(start_joints: np.ndarray, target_joints: np.ndarray,
                           max_velocity: float, dt: float) -> np.ndarray:
    """Straight line in joint space, velocity-limited. Excludes the start point."""
    start_joints = np.asarray(start_joints, float)
    target_joints = np.asarray(target_joints, float)
    distance = np.abs(target_joints - start_joints)
    duration = np.max(distance / max_velocity)
    total_steps = int(np.ceil(duration / dt))
    return np.linspace(start_joints, target_joints, total_steps + 1)[1:]


def quaternion_slerp(q0: np.ndarray, q1: np.ndarray, fraction: float) -> np.ndarray:
    q0 = np.asarray(q0, float) / np.linalg.norm(q0)
    q1 = np.asarray(q1, float) / np.linalg.norm(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        result = q0 + fraction * (q1 - q0)
        return result / np.linalg.norm(result)
    theta_0 = np.arccos(dot)
    sin_theta_0 = np.sin(theta_0)
    theta_f = theta_0 * fraction
    s0 = np.cos(theta_f) - dot * np.sin(theta_f) / sin_theta_0
    s1 = np.sin(theta_f) / sin_theta_0
    return (s0 * q0) + (s1 * q1)


def plan_cartesian_trajectory(start_joints: np.ndarray, target_pos: np.ndarray,
                              target_quat: np.ndarray, max_velocity: float, dt: float) -> np.ndarray:
    """Straight line in Cartesian space, interpolating position and orientation,
    solving IK per waypoint."""
    start_pos, start_quat = FrankaKinematics.forward(start_joints)
    distance = float(np.linalg.norm(np.asarray(target_pos, float) - start_pos))
    duration = 1.0 if distance < 1e-4 else distance / max_velocity
    total_steps = int(np.ceil(duration / dt))
    fractions = np.linspace(0.0, 1.0, total_steps + 1)[1:]

    traj = []
    current = np.asarray(start_joints, float)
    for frac in fractions:
        wp_pos = start_pos + frac * (np.asarray(target_pos, float) - start_pos)
        wp_quat = quaternion_slerp(start_quat, target_quat, frac)
        current = FrankaKinematics.inverse(current, wp_pos, wp_quat)
        traj.append(current)
    return np.array(traj)


def plan_settle_trajectory(joints: np.ndarray, time: float, dt: float) -> np.ndarray:
    steps = max(1, int(time / dt))
    return np.tile(np.asarray(joints, float), (steps, 1))


def stitch_trajectories(*trajectories: np.ndarray) -> np.ndarray:
    return np.concatenate(trajectories, axis=0)
