from __future__ import annotations

from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np

from src.growth_rate.empirical.growth_rates_by_time_horizon import (
    EmpiricalGrowthRatesByTimeHorizon,
)
from src.log_wealth_computer.log_wealth_computer import LogWealthComputer  # noqa: E402
from src.stochastic_differential_equations.interface import (
    TimeSeriesPaths,
)
from src.tiny_types.time_horizon import TimeHorizon

plt.style.use("ggplot")


class EmpiricalGrowthRateComputer:
    def __init__(
        self,
        trading_strategy: Callable[
            [np.ndarray[float], np.ndarray[[float]]], np.ndarray[[float]]
        ],
    ):
        self.trading_strategy = trading_strategy
        self.log_wealth_computer = LogWealthComputer(
            trading_strategy=self.trading_strategy
        )

    def compute_along_ito_paths(
        self,
        time_horizon: float,
        ito_paths: TimeSeriesPaths,
    ) -> np.ndarray[float]:
        log_wealth_path = self.log_wealth_computer.compute_along_ito_paths(
            ito_paths=ito_paths,
        )
        idx_of_closest_time_step_in_grid = (
            log_wealth_path.time_grid.find_idx_of_closest_time_grid_value(
                time_step=time_horizon,
            )
        )
        log_wealth_at_time_horizon = log_wealth_path.mc_samples[
            :, idx_of_closest_time_step_in_grid
        ]
        return log_wealth_at_time_horizon / time_horizon

    def compute_along_ito_paths_for_set_of_time_horizons(
        self,
        time_horizons: list[TimeHorizon],
        ito_paths: TimeSeriesPaths,
    ) -> EmpiricalGrowthRatesByTimeHorizon:
        growth_rates = {}
        for ths in time_horizons:
            growth_rates[ths] = self.compute_along_ito_paths(
                time_horizon=ths,
                ito_paths=ito_paths,
            )

        growth_rates_by_time_horizon = EmpiricalGrowthRatesByTimeHorizon(
            growth_rates=growth_rates
        )
        return growth_rates_by_time_horizon
