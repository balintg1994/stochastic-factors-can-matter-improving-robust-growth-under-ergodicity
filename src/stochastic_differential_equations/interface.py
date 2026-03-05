from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from src.covariance.strategy.interface import CovarianceStrategy
from src.tiny_types.time_grid import EquallySpacedTimeGrid


class SDEInterface:
    def __init__(
        self,
        initial_X: float,
        initial_Y: float,
        drift_X: Callable[[np.ndarray[float], np.ndarray[float]], np.ndarray[float]],
        drift_Y: Callable[[np.ndarray[float], np.ndarray[float]], np.ndarray[float]],
        matrix_C: CovarianceStrategy,
    ) -> None:
        self.initial_X = initial_X
        self.initial_Y = initial_Y
        self.drift_X = drift_X
        self.drift_Y = drift_Y
        self.matrix_C = matrix_C

    def simulate(
        self,
        n_samples: int,
        time_grid: EquallySpacedTimeGrid,
    ) -> TimeSeriesPaths:
        """
        The output is a dictionary with keys given by the
        various time steps and value being a np.ndarray
        of shape [n_samples, 2].
        The X (respectively Y) coordinates are saved
        to [:, 0] (respectively [:, 1]).
        """

        mc_samples = self._simulate_np(
            n_samples=n_samples,
            n_time_steps=time_grid.n_time_steps,
            dt=time_grid.dt,
        )

        return TimeSeriesPaths(
            time_grid=time_grid,
            mc_samples=mc_samples,
            associated_sde=self,
        )

    # @njit
    def _simulate_np(
        self,
        n_samples: int,
        n_time_steps: int,
        dt: float,
    ) -> np.ndarray[float]:
        """
        Numpy helper function for simulate. Allows numpy to vectorize must operations.
        """

        mc_samples = np.zeros([n_samples, n_time_steps, 2])
        mc_samples[:, 0, 0] = self.initial_X
        mc_samples[:, 0, 1] = self.initial_Y
        for k in range(1, n_time_steps):
            previous = mc_samples[:, k - 1, :]
            previous_x = previous[:, 0]
            previous_y = previous[:, 1]
            drift_X = self.drift_X(previous_x, previous_y)
            drift_Y = self.drift_Y(previous_x, previous_y)
            cholesky_expanded = np.broadcast_to(
                self.matrix_C.evaluate(previous_x, previous_y).cholesky_factor,
                (n_samples, 2, 2),
            )
            dW = np.random.normal(0, 1, size=(n_samples, 2, 1))
            diffusion = np.linalg.matmul(cholesky_expanded, dW)[:, :, 0]
            mc_samples[:, k, 0] = (
                previous_x + drift_X * dt + np.sqrt(dt) * diffusion[:, 0]
            )
            mc_samples[:, k, 1] = (
                previous_y + drift_Y * dt + np.sqrt(dt) * diffusion[:, 1]
            )

        return mc_samples


@dataclass(frozen=True)
class TimeSeriesPaths:
    time_grid: EquallySpacedTimeGrid
    mc_samples: np.ndarray[float]  # shape: [n_samples, n_time_steps, dim]
    associated_sde: SDEInterface | None = None
