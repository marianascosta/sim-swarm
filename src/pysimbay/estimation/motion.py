from abc import ABC
from abc import abstractmethod

import numpy as np


class BaseMotionModel(ABC):
    @abstractmethod
    def propagate(self, particles: np.ndarray, control_input: dict) -> np.ndarray:
        ...

    @abstractmethod
    def change_internal_state(self, particles: np.ndarray, real_state: dict) -> None:
        """Forces the model's internal state to match the provided particles."""
        ...
