import numpy as np

from src.covariance.covariance_matrix import CovarianceMatrix
from src.covariance.strategy.interface import CovarianceStrategy


class CovarianceConstant(CovarianceStrategy):
    def __init__(
        self,
        X: float,
        XY: float,
        Y: float,
    ) -> None:
        self.X = X
        self.XY = XY
        self.Y = Y

    def evaluate(
        self,
        x: np.ndarray[float],
        y: np.ndarray[float],
    ) -> CovarianceMatrix:
        return CovarianceMatrix(
            X=self.X,
            XY=self.XY,
            Y=self.Y,
        )
