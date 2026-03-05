from dataclasses import dataclass

import numpy as np


@dataclass
class MeanVector:
    X: float
    Y: float

    def to_numpy(self):
        return np.array([self.X, self.Y])
