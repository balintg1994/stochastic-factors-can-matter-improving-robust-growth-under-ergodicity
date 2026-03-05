from __future__ import annotations

from collections.abc import Callable

import numpy as np

from src.covariance.covariance_matrix import CovarianceMatrix
from src.covariance.strategy.interface import CovarianceStrategy


class CovarianceMatrixFunction(CovarianceStrategy):
    def __init__(
        self,
        X: Callable[[np.ndarray[float], np.ndarray[float]], np.ndarray[float]],
        XY: Callable[[np.ndarray[float], np.ndarray[float]], np.ndarray[float]],
        Y: Callable[[np.ndarray[float], np.ndarray[float]], np.ndarray[float]],
    ) -> None:
        self.X = X
        self.XY = XY
        self.Y = Y

    def evaluate(self, x: np.ndarray[float], y: np.ndarray[float]) -> CovarianceMatrix:
        return CovarianceMatrix(
            X=self.X(x, y),
            XY=self.XY(x, y),
            Y=self.Y(x, y),
        )
