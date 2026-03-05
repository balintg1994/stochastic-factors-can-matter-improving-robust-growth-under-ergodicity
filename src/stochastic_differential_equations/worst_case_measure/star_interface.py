from collections.abc import Callable

import numpy as np

from src.covariance.strategy.interface import CovarianceStrategy
from src.stochastic_differential_equations.interface import SDEInterface
from src.stochastic_differential_equations.worst_case_measure.x_drift_under_worst_case_measure import (  # noqa: E501
    XDriftUnderWorstCaseMeasure,
)


class SDEInterfaceWorstCaseMeasure(SDEInterface):
    def __init__(
        self,
        initial_X: float,
        initial_Y: float,
        optimal_strategy: Callable[
            [np.ndarray[float], np.ndarray[float]], np.ndarray[[float]]
        ],
        drift_Y: Callable[[np.ndarray[float], np.ndarray[float]], np.ndarray[[float]]],
        matrix_C: CovarianceStrategy,
    ):
        drift_X = XDriftUnderWorstCaseMeasure(
            C=matrix_C,
            optimal_strategy=optimal_strategy,
        )
        super().__init__(
            initial_X=initial_X,
            initial_Y=initial_Y,
            drift_X=drift_X,
            drift_Y=drift_Y,
            matrix_C=matrix_C,
        )
