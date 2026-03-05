import numpy as np

from src.covariance.strategy.covariance_constant import CovarianceConstant


class GaussianGradientInYOfV:
    def __init__(
        self,
        C: CovarianceConstant,
        Sigma: CovarianceConstant,
    ) -> None:
        self._ensure_constant_covariance_matrix_strategy(C)
        self._ensure_constant_covariance_matrix_strategy(Sigma)
        self.C = C.evaluate(None, None)
        self.Sigma = Sigma.evaluate(None, None)

    def __call__(self, x: np.ndarray[float], y: np.ndarray[float]) -> np.ndarray[float]:
        C0 = self.Sigma.inverse.XY + (self.C.XY * self.Sigma.inverse.X) / self.C.Y
        D0 = self.Sigma.inverse.Y + (self.C.XY * self.Sigma.inverse.XY) / self.C.Y
        B = self.Sigma.inverse.XY + (self.C.XY * self.Sigma.inverse.Y) / self.C.X
        term_1 = -0.5 * (C0 * x + D0 * y)
        term_2 = (
            -0.5
            * (B * self.C.X * (self.Sigma.inverse.X * x + self.Sigma.inverse.XY * y))
            / (self.C.Y * self.Sigma.inverse.Y)
        )
        return term_1 + term_2

    @staticmethod
    def _ensure_constant_covariance_matrix_strategy(
        strategy: CovarianceConstant,
    ) -> None:
        if not isinstance(strategy, CovarianceConstant):
            raise ValueError(
                "GaussianYDrift requires a 'CovarianceConstant' strategy. "
            )
