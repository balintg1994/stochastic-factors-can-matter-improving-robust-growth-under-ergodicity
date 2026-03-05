from __future__ import annotations

import logging
from abc import abstractmethod

import numpy as np

logger = logging.getLogger(__name__)


class OptimalStrategy:
    @abstractmethod
    def __call__(self, x: np.ndarray[float], y: np.ndarray[float]) -> np.ndarray[float]:
        pass
