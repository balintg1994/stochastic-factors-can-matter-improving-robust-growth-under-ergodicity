from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Interval:
    lower: float
    upper: float

    def __post_init__(self):
        if self.upper < self.lower:
            raise ValueError(
                "The lower bound of the interval must be <= than then upper bound. "
            )
