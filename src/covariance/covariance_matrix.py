from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np


@dataclass(frozen=True)
class CovarianceMatrix:
    # Supports vectorisation along Monte Carlo samples via numpy
    X: float | np.ndarray[float]
    XY: float | np.ndarray[float]
    Y: float | np.ndarray[float]

    def __post_init__(self):
        self._ensure_valid_covariance_matrix()
        if isinstance(self.X, np.ndarray):
            assert isinstance(self.Y, np.ndarray)
            assert isinstance(self.XY, np.ndarray)
            assert self.X.shape == self.XY.shape and self.XY.shape == self.Y.shape
            assert self.X.ndim == 1

    def _ensure_valid_covariance_matrix(self):
        # by construction, the matrix is symmetric
        self._ensure_positive_semidefinite()

    def _ensure_positive_semidefinite(self):
        condition_1 = np.asarray(self.X) >= 0
        condition_2 = np.asarray(self.determinant) >= 0
        is_positive_semidefinite = np.logical_and(condition_1, condition_2).all()
        if not is_positive_semidefinite:
            raise NotPositiveSemidefiniteMatrixError(
                "The provided matrix is not positive semidefinite. "
            )

    @cached_property
    def determinant(self):
        return self.X * self.Y - self.XY**2

    @cached_property
    def correlation_X_Y(self):
        return self.XY / np.sqrt(self.X * self.Y)

    @cached_property
    def volatility_X(self):
        return np.sqrt(self.X)

    @cached_property
    def volatility_Y(self):
        return np.sqrt(self.Y)

    @cached_property
    def inverse(self):
        return CovarianceMatrix(
            X=self.Y / self.determinant,
            XY=-self.XY / self.determinant,
            Y=self.X / self.determinant,
        )

    def to_numpy(self):
        if isinstance(self.X, np.ndarray):
            n_samples = self.X.shape[0]
            return np.stack(
                [
                    [
                        [self.X[i], self.XY[i]],
                        [self.XY[i], self.Y[i]],
                    ]
                    for i in range(n_samples)
                ],
                axis=0,
            )

        return np.array(
            [
                [self.X, self.XY],
                [self.XY, self.Y],
            ]
        )

    @cached_property
    def cholesky_factor(self):
        return np.linalg.cholesky(self.to_numpy())


class NotPositiveSemidefiniteMatrixError(ValueError):
    pass
