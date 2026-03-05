from src.covariance.strategy.covariance_constant import CovarianceConstant
from src.examples.gaussian.optimal_strategies.theta_star import (
    GaussianThetaStarStrategy,
)
from src.examples.gaussian.worst_case_measures.star.y_drift import GaussianYDrift
from src.stochastic_differential_equations.worst_case_measure.star_interface import (
    SDEInterfaceWorstCaseMeasure,
)


class GaussianSDE(SDEInterfaceWorstCaseMeasure):
    def __init__(
        self,
        initial_X: float,
        initial_Y: float,
        Sigma: CovarianceConstant,
        matrix_C: CovarianceConstant,
        beta_X: float,
    ):
        self._ensure_constant_covariance_matrix_strategy(Sigma)
        self._ensure_constant_covariance_matrix_strategy(matrix_C)

        optimal_strategy = GaussianThetaStarStrategy(
            C=matrix_C,
            Sigma=Sigma,
            beta_X=beta_X,
        )
        drift_Y = GaussianYDrift(
            C=matrix_C,
            Sigma=Sigma,
            beta_X=beta_X,
        )
        super().__init__(
            initial_X=initial_X,
            initial_Y=initial_Y,
            optimal_strategy=optimal_strategy,
            drift_Y=drift_Y,
            matrix_C=matrix_C,
        )

    @staticmethod
    def _ensure_constant_covariance_matrix_strategy(
        strategy: CovarianceConstant,
    ) -> None:
        if not isinstance(strategy, CovarianceConstant):
            raise ValueError(
                "GaussianSDE requires a constant 'CovarianceConstant' strategy. "
            )
