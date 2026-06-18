from __future__ import annotations

import numpy as np

from pysimbay.likelihood import Likelihood, ProximityLikelihood
from pysimbay.problem import Problem


class Position1DProblem(Problem):
    """Estimate an object's position along a single axis from contact events."""

    def __init__(self, axis: tuple[float, float], bandwidth: float = 0.05) -> None:
        self.axis = axis
        self.bandwidth = bandwidth

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.array([self.axis[0]], dtype=float),
            np.array([self.axis[1]], dtype=float),
        )

    def likelihood(self) -> Likelihood:
        return ProximityLikelihood(bandwidth=self.bandwidth)
