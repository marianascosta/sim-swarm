from pysimbay.robot.base import Robot

__all__ = [
    "MujocoRobot",
    "Robot",
    "WarpRobot",
]

_LAZY: dict[str, tuple[str, str]] = {
    "MujocoRobot": ("pysimbay.robot.mujoco", "MujocoRobot"),
    "WarpRobot": ("pysimbay.robot.warp", "WarpRobot"),
}


def __getattr__(name: str):
    if name in _LAZY:
        module_path, attr = _LAZY[name]
        from importlib import import_module
        mod = import_module(module_path)
        return getattr(mod, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
