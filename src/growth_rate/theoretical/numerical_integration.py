from collections.abc import Callable

import numpy as np
from scipy.integrate import dblquad, quad

from src.covariance.strategy.interface import CovarianceStrategy
from src.domain.domain import Domain
from src.domain.interval import Interval
from src.growth_rate.theoretical.computer_interface import TheoreticalGrowthRateComputer


class LambdaStarComputerNumericalIntegration(TheoreticalGrowthRateComputer):
    def __init__(
        self,
        theta_star: Callable[[np.ndarray[float], np.ndarray[float]], np.ndarray[float]],
        matrix_C: CovarianceStrategy,
        ergodic_density: Callable,  # TODO: improve type annotation
        domain: Domain,
    ):
        self.theta_star = theta_star
        self.matrix_C = matrix_C
        self.ergodic_density = ergodic_density
        self.domain = domain

    def compute(self):
        def integrand(x, y):
            return (
                self.matrix_C.evaluate(x, y).X
                * self.theta_star(x, y) ** 2
                * self.ergodic_density(np.array([x, y]))
            )

        integral, _ = dblquad(
            integrand,
            self.domain.E.lower,
            self.domain.E.upper,
            lambda x: self.domain.D.lower,
            lambda x: self.domain.D.upper,
        )
        optimal_growth_rate = 0.5 * integral
        return optimal_growth_rate


class LambdaHatComputerNumericalIntegration(TheoreticalGrowthRateComputer):
    def __init__(
        self,
        theta_hat: Callable[[np.ndarray[float], np.ndarray[float]], np.ndarray[float]],
        A: Callable[[np.ndarray[float]], np.ndarray[float]],
        E_domain: Interval,
    ) -> None:
        self.theta_hat = theta_hat
        self.A = A
        self.E_domain = E_domain

    def compute(self) -> float:
        def integrand(x):
            return self.A(x) * self.theta_hat(x, None) ** 2  # noqa: E731

        integral, _ = quad(integrand, self.E_domain.lower, self.E_domain.upper)
        optimal_growth_rate = 0.5 * integral
        return optimal_growth_rate
