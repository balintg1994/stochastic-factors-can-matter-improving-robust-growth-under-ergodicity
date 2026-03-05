from src.covariance.strategy.covariance_constant import CovarianceConstant
from src.covariance.strategy.interface import CovarianceStrategy
from src.examples.gaussian.helper_function_mx_my import GaussianMxMy
from src.growth_rate.theoretical.computer_interface import TheoreticalGrowthRateComputer


class GaussianLambdaStarComputerAnalytical(TheoreticalGrowthRateComputer):
    def __init__(
        self,
        matrix_C: CovarianceStrategy,
        Sigma: CovarianceStrategy,
        beta_X: float,
    ):
        self._ensure_constant_covariance_matrix_strategy(matrix_C)
        self._ensure_constant_covariance_matrix_strategy(Sigma)

        self.C = matrix_C.evaluate(None, None)
        self.Sigma = Sigma.evaluate(None, None)
        self.beta_X = beta_X

        self.M_X, self.M_Y = GaussianMxMy(
            matrix_C=matrix_C,
            Sigma=Sigma,
            beta_X=beta_X,
        ).compute()

    def compute(self):
        term_1 = 0.125 * (self.C.X * self.Sigma.X * self.M_X**2)
        term_2 = 0.25 * (self.M_X * self.M_Y * self.C.X * self.Sigma.XY)
        term_3 = 0.125 * (self.C.X * self.Sigma.Y * self.M_Y**2)

        return term_1 + term_2 + term_3

    @staticmethod
    def _ensure_constant_covariance_matrix_strategy(
        strategy: CovarianceConstant,
    ) -> None:
        if not isinstance(strategy, CovarianceConstant):
            raise ValueError(
                "GaussianLambdaStarComputerAnalytical requires a 'CovarianceConstant' strategy. "  # noqa: E501
            )


class GaussianLambdaHatComputerAnalytical(TheoreticalGrowthRateComputer):
    def __init__(
        self,
        matrix_C: CovarianceStrategy,
        Sigma: CovarianceStrategy,
    ):
        self._ensure_constant_covariance_matrix_strategy(matrix_C)
        self._ensure_constant_covariance_matrix_strategy(Sigma)

        self.C = matrix_C.evaluate(None, None)
        self.Sigma = Sigma.evaluate(None, None)

    def compute(self):
        return 0.125 * self.C.X / self.Sigma.X

    @staticmethod
    def _ensure_constant_covariance_matrix_strategy(
        strategy: CovarianceConstant,
    ) -> None:
        if not isinstance(strategy, CovarianceConstant):
            raise ValueError(
                "GaussianLambdaHatComputerAnalytical requires a 'CovarianceConstant' strategy. "  # noqa: E501
            )


class GaussianLambdaMixComputerAnalytical(TheoreticalGrowthRateComputer):
    def __init__(
        self,
        matrix_C: CovarianceStrategy,
        Sigma: CovarianceStrategy,
        beta_X: float,
    ):
        self._ensure_constant_covariance_matrix_strategy(matrix_C)
        self._ensure_constant_covariance_matrix_strategy(Sigma)

        self.C = matrix_C.evaluate(None, None)
        self.Sigma = Sigma.evaluate(None, None)
        self.beta_X = beta_X
        self.lambda_star = GaussianLambdaStarComputerAnalytical(
            matrix_C=matrix_C, Sigma=Sigma, beta_X=beta_X
        ).compute()

        self.M_X, self.M_Y = GaussianMxMy(
            matrix_C=matrix_C,
            Sigma=Sigma,
            beta_X=beta_X,
        ).compute()

    def compute(self):
        term_1 = 0.25 * self.M_X * self.C.X
        term_2 = 0.25 * (self.M_Y * self.C.X * self.Sigma.XY / self.Sigma.X)
        return term_1 + term_2 - self.lambda_star

    @staticmethod
    def _ensure_constant_covariance_matrix_strategy(
        strategy: CovarianceConstant,
    ) -> None:
        if not isinstance(strategy, CovarianceConstant):
            raise ValueError(
                "GaussianMixedLambdaComputerAnalytical requires a 'CovarianceConstant' strategy. "  # noqa: E501
            )
