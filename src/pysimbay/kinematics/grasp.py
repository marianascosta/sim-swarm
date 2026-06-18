"""Grasp-and-lift planning. Ported from Simbay master's grab_and_lift skill,
but returns a control plan (joint + gripper per step) instead of executing on a
live robot, so it can be embedded into filter Steps.

Sequence: approach above object -> settle -> descend to object -> settle ->
close gripper -> lift back up -> hold aloft. Mass is observable during the hold
(the hand supports the object's weight).

``dt`` is the per-control time, i.e. sim_dt * substeps, because each filter step
integrates ``substeps`` physics steps for one control."""
from __future__ import annotations

import numpy as np

from pysimbay.kinematics.franka import FrankaKinematics
from pysimbay.kinematics.trajectory import (
    plan_joints_trajectory,
    plan_settle_trajectory,
    stitch_trajectories,
)

# Tool pointing straight down (gripper z-axis -> -world-z).
_TOOL_QUAT_DOWN = np.array([0.0, 1.0, 0.0, 0.0])


def plan_grab_and_lift(
    start_joints,
    obj_pos,
    lift_height: float,
    dt: float,
    *,
    max_velocity: float = 2.5,
    settle_time: float = 0.5,
    close_time: float = 0.3,
    hold_time: float = 1.0,
    gripper_open: float = 0.08,
    gripper_closed: float = 0.0,
    target_quat=_TOOL_QUAT_DOWN,
) -> tuple[list[dict], int]:
    """Return (controls, n_hold). ``controls`` is one {"joints", "gripper"} dict
    per filter step; ``n_hold`` is the length of the trailing hold window where
    the mass-dependent lift force is measured (use it to set warmup_steps)."""
    obj_pos = np.asarray(obj_pos, float)
    tq = np.asarray(target_quat, float)
    start = np.asarray(start_joints, float)[:7]
    lift_pos = obj_pos + lift_height * np.array([0.0, 0.0, 1.0])

    lift_q = FrankaKinematics.inverse(start, lift_pos, tq)[:7]
    grab_q = FrankaKinematics.inverse(lift_q, obj_pos, tq)[:7]

    approach = plan_joints_trajectory(start, lift_q, max_velocity, dt)
    appr_settle = plan_settle_trajectory(lift_q, settle_time, dt)
    descend = plan_joints_trajectory(lift_q, grab_q, max_velocity, dt)
    desc_settle = plan_settle_trajectory(grab_q, settle_time, dt)
    close = plan_settle_trajectory(grab_q, close_time, dt)   # hold pose, close gripper
    lift = plan_joints_trajectory(grab_q, lift_q, max_velocity, dt)
    hold = plan_settle_trajectory(lift_q, hold_time, dt)     # measurement window

    pre = stitch_trajectories(approach, appr_settle, descend, desc_settle)
    joints = stitch_trajectories(pre, close, lift, hold)

    grippers = (
        [gripper_open] * len(pre)
        + list(np.linspace(gripper_open, gripper_closed, len(close)))
        + [gripper_closed] * (len(lift) + len(hold))
    )
    controls = [
        {"joints": j[:7].tolist(), "gripper": float(g)}
        for j, g in zip(joints, grippers)
    ]
    return controls, int(len(hold))
