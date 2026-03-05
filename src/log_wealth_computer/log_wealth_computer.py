from collections.abc import Callable

import numpy as np

from src.covariance.strategy.interface import CovarianceStrategy
from src.stochastic_differential_equations.interface import TimeSeriesPaths
from src.tiny_types.time_grid import EquallySpacedTimeGrid


class LogWealthComputer:
    """
    Computes the log of the Doleans-Dade exponential
    of a trading strategy depending on (X, Y) against
    X along Monte Carlo paths of a continuous Ito process (X, Y).
    """

    def __init__(
        self,
        trading_strategy: Callable[
            [np.ndarray[float], np.ndarray[float]], np.ndarray[[float]]
        ],
    ):
        self.trading_strategy = trading_strategy

    def compute_along_ito_paths(
        self,
        ito_paths: TimeSeriesPaths,
    ) -> TimeSeriesPaths:
        """
        Input: ito_paths is a TimeSeriesPaths object with
        mc_sample attribute of shape [n_samples, 2].
        The last axis corresponds to realisations of
        a continuous Ito process (X, Y).

        Returns a TimeSeriesPaths object with
        mc_samples attribute of shape [n_samples, ]
        corresponding to the stochastic exponential
        of theta_t = self.trading_strategy(X_t, Y_t) against X_t.
        """
        if not ito_paths.associated_sde:
            raise ValueError(
                "The numerical simulations must correspond to an associated SDE. "
            )

        mc_samples = ito_paths.mc_samples
        n_samples, n_time_steps, dim = mc_samples.shape
        assert dim == 2, "Expected paths from a 2-dimensional Stochastic Process. "
        X_samples = mc_samples[:, :, 0]
        Y_samples = mc_samples[:, :, 1]

        dX = np.diff(X_samples, axis=1)
        # dX[:, k] corresponds to X_samples[:, k + 1] - X_samples[:, k], k=0, 1, 2, .. n_time_steps - 1  # noqa: E501
        dt = ito_paths.time_grid.dt
        X_t = X_samples[:, :-1]  # ensure that strategy is predictable
        Y_t = Y_samples[:, :-1]

        theta_t = self.trading_strategy(X_t, Y_t)

        stochastic_integral = np.cumsum(theta_t * dX, axis=1)
        cholesky_factor = (
            self._compute_cholesky_factor_of_diffusion_from_associated_sde(
                X_t=X_t,
                Y_t=Y_t,
                matrix_C_from_associated_sde=ito_paths.associated_sde.matrix_C,
                n_samples=theta_t.shape[0],
                n_time_steps=theta_t.shape[1],
            )
        )
        quadratic_variation = (
            np.cumsum(
                theta_t**2
                * (cholesky_factor[:, :, 0, 0] ** 2 + cholesky_factor[:, :, 0, 1] ** 2),
                axis=1,
            )
            * dt
        )
        log_wealth = stochastic_integral - 0.5 * quadratic_variation
        return TimeSeriesPaths(
            time_grid=EquallySpacedTimeGrid(ito_paths.time_grid.values[1:]),
            mc_samples=log_wealth,
        )

    @staticmethod
    def _compute_cholesky_factor_of_diffusion_from_associated_sde(
        X_t: np.ndarray[float],
        Y_t: np.ndarray[float],
        matrix_C_from_associated_sde: CovarianceStrategy,
        n_samples: int,
        n_time_steps: int,
    ):
        cholesky_factor = matrix_C_from_associated_sde.evaluate(
            X_t, Y_t
        ).cholesky_factor
        if cholesky_factor.shape == (2, 2):
            cholesky_factor = np.expand_dims(cholesky_factor, axis=0)  # mc_samples axis
        cholesky_factor = np.expand_dims(cholesky_factor, axis=1)  # time axis
        assert cholesky_factor.ndim == 4  # [mc_samples, time_steps, 2, 2]
        cholesky_factor = np.broadcast_to(
            cholesky_factor, (n_samples, n_time_steps, 2, 2)
        )
        return cholesky_factor
