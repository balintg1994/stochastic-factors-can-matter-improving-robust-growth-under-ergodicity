from abc import ABC, abstractmethod
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from src.covariance.strategy.covariance_constant import CovarianceConstant
from src.examples.gaussian.theoretical_growth_rates import (
    GaussianLambdaHatComputerAnalytical,
    GaussianLambdaStarComputerAnalytical,
)


class DeltaLambdaStarLambdaHatComparer(ABC):
    @abstractmethod
    def compute_delta(
        self,
        c_x_values: np.ndarray[float],
        c_y_values: np.ndarray[float],
    ) -> dict[float, dict[float, float]]:
        pass

    def plot(
        self,
        output_path: Path,
    ) -> None:
        # both c_x and c_y must be >=0 to ensure that C is positive semidefinite
        c_x_values = np.linspace(0.01, 0.2, 10)
        c_y_values = np.linspace(0.01, 0.2, 500)

        deltas_lambda_star_lambda_hat = self.compute_delta(c_x_values, c_y_values)

        fig, ax = plt.subplots(
            nrows=1,
            ncols=1,
            figsize=(12, 6),
            dpi=600,
        )
        norm = mpl.colors.Normalize(vmin=min(c_x_values), vmax=max(c_x_values))
        colormap = mpl.cm.viridis
        for _c_x in c_x_values:
            ax.plot(
                c_y_values,
                [v for k, v in deltas_lambda_star_lambda_hat[_c_x].items()],
                alpha=0.4,
                color=colormap(norm(_c_x)),
            )
        sm = mpl.cm.ScalarMappable(
            norm=norm,
            cmap=colormap,
        )
        cbar = plt.colorbar(sm, ax=ax)
        cbar.set_label(r"$c_x$ value")

        ax.set_xlabel(r"$c_y$ value")
        ax.set_ylabel(
            r"$\lambda^* - \widehat{\lambda}$ (equivalently $\widehat{\lambda} - g\left(\vartheta^*, \widehat{\mathbb{P}} \right)$)"  # noqa: E501
        )
        plt.savefig(output_path / "delta_lambda_star_lambda_hat.pdf")


class GaussianDeltaLambdaStarLambdaHatComparer(DeltaLambdaStarLambdaHatComparer):
    def __init__(
        self,
        Sigma: CovarianceConstant,
        c_rho: float,
        beta_X: float,
    ) -> None:
        super().__init__()
        self._ensure_valid_correlation(c_rho)

        self.Sigma = Sigma
        self.c_rho = c_rho
        self.beta_X = beta_X

    @staticmethod
    def _ensure_valid_correlation(c_rho: float):
        if not -1 <= c_rho and c_rho <= 1:
            raise ValueError(
                "The correlation 'c_rho' must lie in the interval [-1, 1]. "
            )

    def compute_delta(
        self,
        c_x_values: np.ndarray[float],
        c_y_values: np.ndarray[float],
    ) -> dict[float, dict[float, float]]:
        deltas = {}
        for c_x in c_x_values:
            deltas[c_x] = {}
            for c_y in c_y_values:
                C = CovarianceConstant(
                    X=c_x,
                    XY=self.c_rho * np.sqrt(c_x * c_y),
                    Y=c_y,
                )
                lambda_star = GaussianLambdaStarComputerAnalytical(
                    matrix_C=C, Sigma=self.Sigma, beta_X=self.beta_X
                ).compute()
                lambda_hat = GaussianLambdaHatComputerAnalytical(
                    matrix_C=C,
                    Sigma=self.Sigma,
                ).compute()
                deltas[c_x][c_y] = lambda_star - lambda_hat
        return deltas
