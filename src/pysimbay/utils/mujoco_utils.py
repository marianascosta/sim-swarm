import os

import mujoco
import numpy as np

from pysimbay.utils.constants import DEFAULT_OBJECT_PROPS
from pysimbay.utils.constants import FRANKA_HOME_QPOS


def load_mujoco_model(xml_path):
    """Build a fresh, independent MuJoCo model from an XML path."""
    try:
        model = mujoco.MjModel.from_xml_path(xml_path)
        data = mujoco.MjData(model)
    except ValueError as e:
        raise ValueError(f"Error loading MuJoCo XML from {xml_path}: {e}")

    data.qpos[:7] = FRANKA_HOME_QPOS
    data.ctrl[:7] = FRANKA_HOME_QPOS
    mujoco.mj_forward(model, data)

    return model, data


def modify_object_properties(model, data, body_name, props):
    """Modify a MuJoCo body safely, preserving the robot's state."""
    try:
        body_id = model.body(body_name).id
        geom_start = model.body_geomadr[body_id]
        geom_num = model.body_geomnum[body_id]
    except KeyError:
        raise ValueError(f"Body {body_name!r} not found") from None

    saved_qpos = data.qpos.copy()
    saved_qvel = data.qvel.copy()
    saved_ctrl = data.ctrl.copy()

    for i in range(geom_num):
        geom_id = geom_start + i

        if "type" in props:
            type_map = {
                "box":      mujoco.mjtGeom.mjGEOM_BOX,
                "sphere":   mujoco.mjtGeom.mjGEOM_SPHERE,
                "capsule":  mujoco.mjtGeom.mjGEOM_CAPSULE,
                "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
            }
            if props["type"] in type_map:
                model.geom_type[geom_id] = type_map[props["type"]]

        if "size" in props:
            model.geom_size[geom_id] = np.array(props["size"])

        if "friction" in props:
            model.geom_friction[geom_id] = np.array(props["friction"])
        if "solref" in props:
            model.geom_solref[geom_id] = np.array(props["solref"])
        if "solimp" in props:
            model.geom_solimp[geom_id] = np.array(props["solimp"])

    if "mass" in props:
        model.body_mass[body_id] = props["mass"]

    mujoco.mj_setConst(model, data)

    data.qpos[:] = saved_qpos
    data.qvel[:] = saved_qvel
    data.ctrl[:] = saved_ctrl

    if "pos" in props or "angle" in props:
        jnt_adr = model.body_jntadr[body_id]
        if jnt_adr != -1:
            qpos_adr = model.jnt_qposadr[jnt_adr]
            dof_adr = model.jnt_dofadr[jnt_adr]

            if "pos" in props:
                data.qpos[qpos_adr : qpos_adr + 3] = np.array(props["pos"])

            if "angle" in props:
                euler = np.array([0.0, 0.0, props["angle"]])
                quat = np.zeros(4)
                mujoco.mju_euler2Quat(quat, euler, "XYZ")
                data.qpos[qpos_adr + 3 : qpos_adr + 7] = quat

            data.qvel[dof_adr : dof_adr + 6] = 0.0

    mujoco.mj_forward(model, data)
