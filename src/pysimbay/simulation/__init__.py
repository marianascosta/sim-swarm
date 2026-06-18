from pysimbay.simulation.base import Simulation
from pysimbay.simulation.factory import build_simulation

__all__ = [
    "MujocoSimulation",
    "NullSimulation",
    "Simulation",
    "WarpSimulation",
    "build_simulation",
]

_LAZY: dict[str, tuple[str, str]] = {
    "MujocoSimulation": ("pysimbay.simulation.mujoco", "MujocoSimulation"),
    "NullSimulation": ("pysimbay.simulation.null", "NullSimulation"),
    "WarpSimulation": ("pysimbay.simulation.warp", "WarpSimulation"),
}


def __getattr__(name: str):
    if name in _LAZY:
        module_path, attr = _LAZY[name]
        from importlib import import_module
        mod = import_module(module_path)
        return getattr(mod, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
