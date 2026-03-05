import numpy as np
from scipy.stats import norm

from src.covariance.strategy.covariance_constant import CovarianceConstant
from src.optimal_strategy.interface import OptimalStrategy


class GaussianAHat:
    def __init__(
        self,
        matrix_C: CovarianceConstant,
        Sigma: CovarianceConstant,
    ) -> None:
        self._ensure_constant_covariance_matrix_strategy(matrix_C)
        self._ensure_constant_covariance_matrix_strategy(Sigma)

        self.matrix_C = matrix_C.evaluate(None, None)
        self.Sigma = Sigma.evaluate(None, None)
        self.marginal_distribution_of_X = norm(
            loc=0.0,
            scale=np.sqrt(self.Sigma.X),
        )

    def __call__(self, x: np.ndarray[float]) -> np.ndarray[float]:
        return self.matrix_C.X * self.marginal_distribution_of_X.pdf(x)

    @staticmethod
    def _ensure_constant_covariance_matrix_strategy(
        strategy: CovarianceConstant,
    ) -> None:
        if not isinstance(strategy, CovarianceConstant):
            raise ValueError("GaussianAHat requires a 'CovarianceConstant' strategy. ")


class GaussianThetaHatStrategy(OptimalStrategy):
    def __init__(
        self,
        Sigma: CovarianceConstant,
    ) -> None:
        self._ensure_constant_covariance_matrix_strategy(Sigma)
        self.Sigma = Sigma.evaluate(None, None)

    def __call__(self, x: np.ndarray[float], _) -> np.ndarray[float]:
        return -0.5 * x / self.Sigma.X

    @staticmethod
    def _ensure_constant_covariance_matrix_strategy(
        strategy: CovarianceConstant,
    ) -> None:
        if not isinstance(strategy, CovarianceConstant):
            raise ValueError(
                "GaussianItkinOptimalStrategy requires a 'CovarianceConstant' strategy. "  # noqa: E501
            )
