import numpy as np

from src.covariance.strategy.covariance_constant import CovarianceConstant


class GaussianYDrift:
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
        self.beta_Y = self._compute_beta_Y()

    def __call__(self, x: np.ndarray[float], y: np.ndarray[float]) -> np.ndarray[float]:
        return self.C.Y * (0.5 * (self.beta_X * x + self.beta_Y * y))

    def _compute_beta_Y(self) -> float:
        term_1 = self.Sigma.inverse.Y
        term_2 = self.Sigma.inverse.XY * self.C.XY / self.C.Y
        C = (
            (self.C.XY * self.Sigma.Y / self.C.Y) - self.Sigma.XY
        ) / self.Sigma.determinant + self.beta_X
        term_3 = C * self.Sigma.XY / self.Sigma.Y
        return -(term_1 + term_2 + term_3)

    @staticmethod
    def _ensure_constant_covariance_matrix_strategy(
        strategy: CovarianceConstant,
    ) -> None:
        if not isinstance(strategy, CovarianceConstant):
            raise ValueError(
                "GaussianYDrift requires a 'CovarianceConstant' strategy. "
            )
