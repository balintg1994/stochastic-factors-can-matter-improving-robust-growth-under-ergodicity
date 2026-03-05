from collections.abc import Callable

import numpy as np
from scipy.stats import t as univariate_t

from src.covariance.strategy.covariance_constant import CovarianceConstant
from src.optimal_strategy.interface import OptimalStrategy


class StudentTThetaStarStrategy(OptimalStrategy):
    def __init__(
        self,
        C: CovarianceConstant,
        ergodic_density: Callable,
        Sigma: CovarianceConstant,
        degrees_of_freedom: int,
    ) -> None:
        # Thanks to ChatGPT for helping in the simplification
        # of the expression of theta_star appearing on page 21
        # of our paper.

        self._ensure_constant_covariance_matrix_strategy(C)
        self._ensure_constant_covariance_matrix_strategy(Sigma)
        self.C = C.evaluate(None, None)
        self.Sigma = Sigma.evaluate(None, None)
        self.degrees_of_freedom = degrees_of_freedom

        self.ergodic_density = ergodic_density
        self.marginal_distribution_of_Y = univariate_t(
            loc=0.0,
            scale=np.sqrt(self.Sigma.Y),
            df=self.degrees_of_freedom,
        )
        self.normalised_conditional_distribution_of_X_given_Y = univariate_t(
            loc=0.0, scale=1.0, df=self.degrees_of_freedom + 1
        )

    def __call__(self, x: np.ndarray[float], y: np.ndarray[float]) -> np.ndarray[float]:
        dlogp_x = (
            -0.5
            * (self.degrees_of_freedom + 2)
            / (self.degrees_of_freedom + self.quadratic_form(x, y))
        )
        dlogp_x *= self.quadratic_form_derivative_x_1(x, y)

        term_2 = 0.5 * self.C.Y / self.C.X
        term_2 *= (
            self.marginal_density_Y(y)
            * self.normalised_conditional_density_X_given_Y(self.normalise_x(x, y))
        ) / self.ergodic_density(np.column_stack([x, y]))
        term_2 *= self.B(x, y)
        return 0.5 * dlogp_x + term_2

    def marginal_density_Y(self, y: np.ndarray[float]) -> np.ndarray[float]:
        return self.marginal_distribution_of_Y.pdf(y)

    def normalised_conditional_density_X_given_Y(
        self, normalised_x: np.ndarray[float]
    ) -> np.ndarray[float]:
        return self.normalised_conditional_distribution_of_X_given_Y.pdf(normalised_x)

    def mu(self, y: np.ndarray[float]) -> np.ndarray[float]:
        factor = self.Sigma.XY / self.Sigma.Y
        return factor * y

    @property
    def mu_derivative_1(self) -> float:
        return self.Sigma.XY / self.Sigma.Y

    def R(self, y: np.ndarray[float]) -> np.ndarray[float]:
        # Defined by the relation tau(y) = b * sqrt(R(y))
        return self.Sigma.Y * self.degrees_of_freedom + y**2

    @property
    def b(self):
        # Defined by the relation tau(y) = b * sqrt(R(y))
        numerator = self.Sigma.determinant
        denominator = (self.degrees_of_freedom + 1) * self.Sigma.Y**2
        return np.sqrt(numerator / denominator)

    def tau(self, y: np.ndarray[float]) -> np.ndarray[float]:
        return self.b * np.sqrt(self.R(y))

    def tau_derivative_1(self, y: np.ndarray[float]) -> np.ndarray[float]:
        numerator = y * self.tau(y)
        denominator = self.R(y)
        return numerator / denominator

    def tau_derivative_2(self, y: np.ndarray[float]) -> np.ndarray[float]:
        numerator = self.b * self.Sigma.Y * self.degrees_of_freedom
        denominator = self.R(y) ** (3 / 2)
        return numerator / denominator

    def normalise_x(
        self, x: np.ndarray[float], y: np.ndarray[float]
    ) -> np.ndarray[float]:
        numerator = x - self.mu(y)
        return numerator / self.tau(y)

    def normalise_x_derivative_y_1(
        self, x: np.ndarray[float], y: np.ndarray[float]
    ) -> np.ndarray[float]:
        term_1 = -self.mu_derivative_1 / self.tau(y)
        term_2 = -(x - self.mu(y)) * self.tau_derivative_1(y) / (self.tau(y) ** 2)
        return term_1 + term_2

    def normalise_x_derivative_y_2(
        self, x: np.ndarray[float], y: np.ndarray[float]
    ) -> np.ndarray[float]:
        term_1 = (2 * self.mu_derivative_1 * self.tau_derivative_1(y)) / (
            self.tau(y) ** 2
        )
        term_2 = -(x - self.mu(y)) * self.tau_derivative_2(y) / (self.tau(y) ** 2)
        term_3 = (
            2 * (x - self.mu(y)) * (self.tau_derivative_1(y) ** 2) / (self.tau(y) ** 3)
        )
        return term_1 + term_2 + term_3

    def quadratic_form(
        self, x: np.ndarray[float], y: np.ndarray[float]
    ) -> np.ndarray[float]:
        # The z^T Sigma^{-1} z term appearing in
        # the bivariate t-distribution's
        # density function (ergodic density)
        term_1 = self.Sigma.Y * (x - self.mu(y)) ** 2 / self.Sigma.determinant
        term_2 = y**2 / self.Sigma.Y
        return term_1 + term_2

    def quadratic_form_derivative_x_1(
        self, x: np.ndarray[float], y: np.ndarray[float]
    ) -> np.ndarray[float]:
        return 2 * (self.Sigma.Y * (x - self.mu(y))) / self.Sigma.determinant

    def B(self, x: np.ndarray[float], y: np.ndarray[float]) -> np.ndarray[float]:
        # Function obtained from the factorisation of
        # partial_y(p_Y partial_y F_{df+1}(x-mu(y)/tau(y))
        # in the form
        # p_Y(y) f_{df+1}(x-mu(y)/tau(y)) B(x, y)
        term_1 = -(self.degrees_of_freedom + 1) / (
            self.degrees_of_freedom * self.Sigma.Y + y**2
        )
        term_1 *= y * self.normalise_x_derivative_y_1(x, y)
        term_2 = -(self.degrees_of_freedom + 2) / (
            self.degrees_of_freedom + 1 + self.normalise_x(x, y) ** 2
        )
        term_2 *= self.normalise_x(x, y) * self.normalise_x_derivative_y_1(x, y) ** 2
        term_2 += self.normalise_x_derivative_y_2(x, y)
        return term_1 + term_2

    @staticmethod
    def _ensure_constant_covariance_matrix_strategy(
        strategy: CovarianceConstant,
    ) -> None:
        if not isinstance(strategy, CovarianceConstant):
            raise ValueError(
                "StudentTOptimalStrategy requires a 'CovarianceConstant' strategy. "
            )
