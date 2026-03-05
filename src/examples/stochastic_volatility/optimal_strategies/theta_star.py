import numpy as np

from src.examples.stochastic_volatility.parameters import Correlation
from src.optimal_strategy.interface import OptimalStrategy


class StochasticVolatilityThetaStarStrategy(OptimalStrategy):
    def __init__(
        self,
        rho: Correlation,
        sigma: float,
        kappa: float,
        nu: float,
    ):
        self.rho = rho.value
        self.sigma = sigma
        self.kappa = kappa
        self.nu = nu

    def __call__(self, x: np.ndarray[float], y: np.ndarray[float]) -> np.ndarray[float]:
        term_1 = -((self.sigma * x) ** 3)
        term_2 = 4 * self.rho * y * (self.sigma * x) ** 2
        term_3 = 4 * (self.kappa - 1.0) * self.sigma * x * y**2
        term_4 = (3 * self.sigma**3 - 4 * self.kappa * self.nu * self.sigma) * x * y
        term_5 = -16 * self.kappa * self.rho * y**3
        term_6 = (
            16 * self.kappa * self.nu * self.rho - 4 * self.rho * self.sigma**2
        ) * y**2
        numerator = term_1 + term_2 + term_3 + term_4 + term_5 + term_6
        denominator = 8 * self.sigma * y**3
        return numerator / denominator
