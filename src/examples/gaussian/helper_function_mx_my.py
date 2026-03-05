from src.covariance.strategy.covariance_constant import CovarianceConstant
from src.covariance.strategy.interface import CovarianceStrategy


class GaussianMxMy:
    def __init__(
        self,
        matrix_C: CovarianceStrategy,
        Sigma: CovarianceStrategy,
        beta_X: float,
    ) -> None:
        self._ensure_constant_covariance_matrix_strategy(matrix_C)
        self._ensure_constant_covariance_matrix_strategy(Sigma)

        self.C = matrix_C.evaluate(None, None)
        self.Sigma = Sigma.evaluate(None, None)
        self.beta_X = beta_X

    def compute(self):
        A = (
            self.Sigma.Y - self.C.XY * self.Sigma.XY / self.C.X
        ) / self.Sigma.determinant
        B = (
            (self.C.XY * self.Sigma.X / self.C.X) - self.Sigma.XY
        ) / self.Sigma.determinant
        C = (
            (self.C.XY * self.Sigma.Y / self.C.Y) - self.Sigma.XY
        ) / self.Sigma.determinant + self.beta_X

        M_X = A - C * (self.C.Y * self.Sigma.XY / (self.C.X * self.Sigma.Y))
        M_Y = B + C * (self.C.Y * self.Sigma.X / (self.C.X * self.Sigma.Y))

        return M_X, M_Y

    @staticmethod
    def _ensure_constant_covariance_matrix_strategy(
        strategy: CovarianceConstant,
    ) -> None:
        if not isinstance(strategy, CovarianceConstant):
            raise ValueError(
                "GaussianLambdaHatComputerAnalytical requires a 'CovarianceConstant' strategy. "  # noqa: E501
            )
