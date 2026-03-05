from __future__ import annotations

from src.domain.domain import Domain
from src.domain.interval import Interval


class DomainBuilder:
    def __init__(self):
        self.__E = None
        self.__D = None

    def set_up_E_domain(self, interval: Interval) -> DomainBuilder:
        self.__E = interval
        return self

    def set_up_D_domain(self, interval: Interval) -> DomainBuilder:
        self.__D = interval
        return self

    def build(self) -> Domain:
        if self.__E is None or self.__D is None:
            raise ValueError(
                "Please set the E and F domains using the appropriate methods. "
            )
        return Domain(
            E=self.__E,
            D=self.__D,
        )
