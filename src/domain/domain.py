from __future__ import annotations

from dataclasses import dataclass

from src.domain.interval import Interval


@dataclass(frozen=True)
class Domain:
    E: Interval
    D: Interval

    def __repr__(self):
        return f"Domain \n E = {self.E} \n D = {self.D}. "
