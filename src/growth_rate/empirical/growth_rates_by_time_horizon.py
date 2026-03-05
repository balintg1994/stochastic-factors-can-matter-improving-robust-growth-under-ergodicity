from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

from src.tiny_types.confidence_interval import ConfidenceInterval
from src.tiny_types.time_horizon import TimeHorizon
from src.utilities.filename_converter import convert_to_safe_filename


@dataclass(frozen=True)
class EmpiricalGrowthRatesByTimeHorizon:
    growth_rates: dict[TimeHorizon, np.ndarray[float]]

    def __post_init__(self):
        self._ensure_monotone_increasing_time_horizons()

    def _ensure_monotone_increasing_time_horizons(self):
        if not list(self.growth_rates.keys()) == sorted(self.growth_rates.keys()):
            raise ValueError(
                "The growth rates must be sorted by increasing time horizons. "
            )

    @cached_property
    def time_horizons(self) -> list[float]:
        return sorted(self.growth_rates.keys())

    @cached_property
    def mean_by_time_horizon(self) -> dict[TimeHorizon, float]:
        mean = {}
        for ths in self.time_horizons:
            mean[TimeHorizon(ths)] = float(np.mean(self.growth_rates[TimeHorizon(ths)]))
        return mean

    @cached_property
    def median_by_time_horizon(self) -> dict[TimeHorizon, float]:
        median = {}
        for ths in self.time_horizons:
            median[TimeHorizon(ths)] = float(
                np.median(self.growth_rates[TimeHorizon(ths)])
            )
        return median

    def two_sided_confidence_interval(
        self, level: float
    ) -> dict[TimeHorizon, ConfidenceInterval]:
        confidence_intervals = {}
        for ths in self.time_horizons:
            lower = float(
                np.percentile(
                    self.growth_rates[TimeHorizon(ths)], (1 - level) / 2 * 100
                )
            )
            upper = float(
                np.percentile(
                    self.growth_rates[TimeHorizon(ths)], (1 - (1 - level) / 2) * 100
                )
            )
            confidence_intervals[TimeHorizon(ths)] = ConfidenceInterval(
                lower=lower,
                upper=upper,
                level=level,
            )
        return confidence_intervals

    @cached_property
    def pct_outliers_by_time_horizon(self) -> dict[TimeHorizon, float]:
        pct_outliers = {}
        for ths in self.time_horizons:
            growth_rates = self.growth_rates[TimeHorizon(ths)]
            q25 = np.percentile(growth_rates, 25)
            q75 = np.percentile(growth_rates, 75)
            iqr = q75 - q25
            is_outlier = growth_rates < q25 - 1.5 * iqr | growth_rates > q75 + 1.5 * iqr
            pct_outliers[TimeHorizon(ths)] = float(
                np.sum(is_outlier) / len(growth_rates)
            )
        return pct_outliers

    def plot_convergence_figure(
        self,
        output_path: Path,
        name: str,
        lambda_star: float | None = None,
        lambda_hat: float | None = None,
    ) -> None:
        x_axis_positions = np.arange(len(self.time_horizons))
        plt.figure(figsize=(12, 7))
        plt.boxplot(
            [v for k, v in self.growth_rates.items()],
            positions=x_axis_positions,
            widths=0.6,
            patch_artist=True,
            boxprops=dict(facecolor="lightblue"),
            meanprops=dict(color="lightblue"),
        )
        plt.plot(
            x_axis_positions,
            [v for k, v in self.mean_by_time_horizon.items()],
            linestyle=":",
            color="orange",
            label="Mean over MC samples",
        )
        if lambda_star:
            plt.axhline(
                lambda_star,
                color="forestgreen",
                linestyle="--",
                label=rf"Theoretical Optimal Growth Rate $\lambda^*$ ({round(lambda_star, 5)})",  # noqa: E501
            )
        if lambda_hat:
            plt.axhline(
                lambda_hat,
                color="limegreen",
                linestyle="--",
                label=rf"Theoretical Optimal Growth Rate $\widehat{{\lambda}}$ ({round(lambda_hat, 5)})",  # noqa: E501
            )
        plt.xticks(x_axis_positions, [str(ths) for ths in self.time_horizons])
        plt.xlabel("Time Horizon (in years)")
        plt.ylabel("Growth Rate")
        plt.title(f"Growth Rate Convergence -- {name}. ")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        safe_filename = convert_to_safe_filename(name)
        plt.savefig(output_path / Path(safe_filename + "_convergence.pdf"))
