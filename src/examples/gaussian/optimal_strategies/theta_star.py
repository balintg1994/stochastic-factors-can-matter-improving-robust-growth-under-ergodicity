import numpy as np

from src.covariance.strategy.covariance_constant import CovarianceConstant
from src.examples.gaussian.helper_function_mx_my import GaussianMxMy
from src.optimal_strategy.interface import OptimalStrategy


class GaussianThetaStarStrategy(OptimalStrategy):
    def __init__(
        self,
        C: CovarianceConstant,
        Sigma: CovarianceConstant,
        beta_X: float,
    ) -> None:
        self._ensure_constant_covariance_matrix_strategy(C)
        self._ensure_constant_covariance_matrix_strategy(Sigma)
        self.C = C.evaluate(None, None)
        self.Sigma = Sigma.evaluate(None, None)
        self.beta_X = beta_X

        self.M_X, self.M_Y = GaussianMxMy(
            matrix_C=C,
            Sigma=Sigma,
            beta_X=beta_X,
        ).compute()

    def __call__(self, x: np.ndarray[float], y: np.ndarray[float]) -> np.ndarray[float]:
        return -0.5 * (self.M_X * x + self.M_Y * y)

    @staticmethod
    def _ensure_constant_covariance_matrix_strategy(
        strategy: CovarianceConstant,
    ) -> None:
        if not isinstance(strategy, CovarianceConstant):
            raise ValueError(
                "GaussianOptimalStrategy requires a 'CovarianceConstant' strategy. "
            )
