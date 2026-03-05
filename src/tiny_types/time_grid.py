from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import cached_property

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EquallySpacedTimeGrid:
    values: np.ndarray

    def __post_init__(self):
        self._ensure_ascending()
        self._ensure_equally_spaced()

    def _ensure_ascending(self) -> None:
        self.values.sort()

    def _ensure_equally_spaced(self) -> None:
        delta = np.diff(self.values, n=1)
        all_equal = np.isclose(np.ptp(delta), 0.0)
        if not all_equal:
            msg = "The 'values' passed to 'EquallySpacedTimeGrid' are not equally spaced. "  # noqa: E501
            raise ValueError(msg)

    @cached_property
    def n_time_steps(self):
        return len(self.values)

    @cached_property
    def dt(self):
        return self.values[1] - self.values[0]

    def find_idx_of_closest_time_grid_value(
        self,
        time_step: float,
        absolute_tolerance: float = 1e-4,
    ) -> float:
        idx = np.argmin(np.abs(self.values - time_step))
        if np.abs(self.values[idx] - time_step) > absolute_tolerance:
            msg = f"Time Grid does not contain {time_step} with {absolute_tolerance} absolute tolerance. Closest grid point found: {self.values[idx]}"  # noqa: E501
            logger.warning(msg)
        return idx
