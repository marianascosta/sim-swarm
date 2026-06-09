from abc import ABC
from abc import abstractmethod

import numpy as np


class BaseMeasurementModel(ABC):
    @abstractmethod
    def compute_likelihoods(self, particles: np.ndarray, observation: dict) -> np.ndarray:
        pass
