from abc import abstractmethod

import numpy as np

from src.covariance.covariance_matrix import CovarianceMatrix


class CovarianceStrategy:
    @abstractmethod
    def evaluate(
        self,
        x: np.ndarray[float] | None,
        y: np.ndarray[float] | None,
    ) -> CovarianceMatrix:
        pass
