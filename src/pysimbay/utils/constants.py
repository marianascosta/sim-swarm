"""Global constants and default physics properties for pysimbay."""

import numpy as np

DEFAULT_OBJECT_PROPS = {
    "mass":     1.0,
    "pos":      (0.55, 0.15, 0.07),
    "angle": np.radians(0),
}

FRANKA_HOME_QPOS = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])

FRANKA_HOME_XYZ = np.array([0.55450, -0.00000, 0.52109])
