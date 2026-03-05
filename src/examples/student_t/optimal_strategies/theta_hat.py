import numpy as np

from src.covariance.strategy.covariance_constant import CovarianceConstant
from src.optimal_strategy.interface import OptimalStrategy


class StudentTThetaHatStrategy(OptimalStrategy):
    def __init__(
        self,
        Sigma: CovarianceConstant,
        degrees_of_freedom: int,
    ) -> None:
        self._ensure_constant_covariance_matrix_strategy(Sigma)
        self.Sigma = Sigma.evaluate(None, None)
        self.degrees_of_freedom = degrees_of_freedom

    def __call__(self, x: np.ndarray[float], _) -> np.ndarray[float]:
        numerator = (self.degrees_of_freedom + 1) * x
        denominator = self.degrees_of_freedom * self.Sigma.X + x**2
        return -0.5 * numerator / denominator

    @staticmethod
    def _ensure_constant_covariance_matrix_strategy(
        strategy: CovarianceConstant,
    ) -> None:
        if not isinstance(strategy, CovarianceConstant):
            raise ValueError(
                "StudentTItkinOptimalStrategy requires a 'CovarianceConstant' strategy. "  # noqa: E501
            )
