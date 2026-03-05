from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ConfidenceInterval:
    lower: float
    upper: float
    level: float

    def __post_init__(self):
        if self.level > 1.0 or self.level < 0.0:
            raise ValueError("Level must be between 0 and 1. ")
