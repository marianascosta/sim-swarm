from __future__ import annotations

from typing import Any

import numpy as np

from pysimbay.likelihood import Likelihood, ProximityLikelihood
from pysimbay.problem import Problem


class Position2DProblem(Problem):

    def __init__(
        self,
        x: tuple[float, float],
        y: tuple[float, float],
        bandwidth: float = 0.05,
    ) -> None:
        self.x = x
        self.y = y
        self.bandwidth = bandwidth

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.array([self.x[0], self.y[0]], dtype=float),
            np.array([self.x[1], self.y[1]], dtype=float),
        )

    def likelihood(self) -> Likelihood:
        return ProximityLikelihood(bandwidth=self.bandwidth)
