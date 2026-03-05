from collections.abc import Callable

import numpy as np

from src.covariance.strategy.interface import CovarianceStrategy
from src.stochastic_differential_equations.interface import SDEInterface
from src.stochastic_differential_equations.worst_case_measure.x_drift_under_worst_case_measure import (  # noqa: E501
    XDriftUnderWorstCaseMeasure as XDriftUnderItkinWorstCaseMeasure,
)


class SDEInterfaceHatWorstCaseMeasure(SDEInterface):
    def __init__(
        self,
        initial_X: float,
        initial_Y: float,
        optimal_strategy: Callable[
            [np.ndarray[float], np.ndarray[float]], np.ndarray[[float]]
        ],
        gradient_in_y_of_v: Callable[
            [np.ndarray[float], np.ndarray[float]], np.ndarray[[float]]
        ],
        matrix_C: CovarianceStrategy,
    ):
        drift_X = XDriftUnderItkinWorstCaseMeasure(
            C=matrix_C,
            optimal_strategy=optimal_strategy,
        )
        drift_Y = YDriftUnderHatWorstCaseMeasure(
            C=matrix_C,
            gradient_in_y_of_v=gradient_in_y_of_v,
        )

        super().__init__(
            initial_X=initial_X,
            initial_Y=initial_Y,
            drift_X=drift_X,
            drift_Y=drift_Y,
            matrix_C=matrix_C,
        )


class YDriftUnderHatWorstCaseMeasure:
    def __init__(
        self,
        C: CovarianceStrategy,
        gradient_in_y_of_v: Callable[
            [np.ndarray[float], np.ndarray[float]], np.ndarray[float]
        ],
    ) -> None:
        self.C = C
        self.gradient_in_y_of_v = gradient_in_y_of_v

    def __call__(self, x: np.ndarray[float], y: np.ndarray[float]) -> np.ndarray[float]:
        return self.C.evaluate(x, y).Y * self.gradient_in_y_of_v(x, y)
