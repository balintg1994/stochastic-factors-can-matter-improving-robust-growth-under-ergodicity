from src.covariance.strategy.covariance_constant import CovarianceConstant
from src.examples.gaussian.optimal_strategies.theta_hat import GaussianThetaHatStrategy
from src.examples.gaussian.worst_case_measures.hat.gradient_y_of_v import (
    GaussianGradientInYOfV,
)
from src.stochastic_differential_equations.worst_case_measure.hat_interface import (
    SDEInterfaceHatWorstCaseMeasure,
)


class GaussianSDEHat(SDEInterfaceHatWorstCaseMeasure):
    def __init__(
        self,
        initial_X: float,
        initial_Y: float,
        Sigma: CovarianceConstant,
        matrix_C: CovarianceConstant,
    ):
        self._ensure_constant_covariance_matrix_strategy(Sigma)
        self._ensure_constant_covariance_matrix_strategy(matrix_C)

        optimal_strategy = GaussianThetaHatStrategy(
            Sigma=Sigma,
        )
        gradient_in_y_of_v = GaussianGradientInYOfV(
            C=matrix_C,
            Sigma=Sigma,
        )
        super().__init__(
            initial_X=initial_X,
            initial_Y=initial_Y,
            optimal_strategy=optimal_strategy,
            gradient_in_y_of_v=gradient_in_y_of_v,
            matrix_C=matrix_C,
        )

    @staticmethod
    def _ensure_constant_covariance_matrix_strategy(
        strategy: CovarianceConstant,
    ) -> None:
        if not isinstance(strategy, CovarianceConstant):
            raise ValueError(
                "GaussianSDEItkin requires a constant 'CovarianceConstant' strategy. "
            )
