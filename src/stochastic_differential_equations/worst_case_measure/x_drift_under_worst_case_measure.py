from collections.abc import Callable

import numpy as np

from src.covariance.strategy.interface import CovarianceStrategy


class XDriftUnderWorstCaseMeasure:
    def __init__(
        self,
        C: CovarianceStrategy,
        optimal_strategy: Callable[
            [np.ndarray[float], np.ndarray[float]], np.ndarray[float]
        ],
    ) -> None:
        self.C = C
        self.optimal_strategy = optimal_strategy

    def __call__(self, x: np.ndarray[float], y: np.ndarray[float]) -> np.ndarray[float]:
        return self.C.evaluate(x, y).X * self.optimal_strategy(x, y)
