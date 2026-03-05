import numpy as np
from scipy.special import gamma, kv

from src.optimal_strategy.interface import OptimalStrategy


class StochasticVolatilityThetaHatStrategy(OptimalStrategy):
    def __init__(
        self,
        alpha: float,
        beta: float,
    ):
        self.alpha = alpha
        self.beta = beta

    def __call__(self, x: np.ndarray[float], y: np.ndarray[float]) -> np.ndarray[float]:
        factor = -self.alpha / (2 * self.beta)
        ratio_of_marginals = self.marginal_distribution_in_x_with_parameters(
            alpha=self.alpha,
            beta=self.beta,
            x=x,
        ) / self.marginal_distribution_in_x_with_parameters(
            alpha=self.alpha + 1,
            beta=self.beta,
            x=x,
        )
        return factor * x * ratio_of_marginals

    def marginal_distribution_in_x_with_parameters(
        self, alpha: float, beta: float, x: np.ndarray[float]
    ) -> np.ndarray[float]:
        # Acknowledgement: Thank you to ChatGPT for supporting in the analytical
        # integration of the joint density.
        numerator = (2 ** (0.75 - 0.5 * alpha)) * (beta ** (0.5 * alpha + 0.25))
        denominator = np.sqrt(np.pi) * gamma(alpha)
        factor = numerator / denominator
        return (
            factor
            * np.abs(x) ** (alpha - 0.5)
            * kv(alpha - 0.5, np.sqrt(2 * beta) * np.abs(x))
        )
