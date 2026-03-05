import logging
from pathlib import Path

import numpy as np

from src.growth_rate.empirical.computer import EmpiricalGrowthRateComputer
from src.growth_rate.theoretical.computer_interface import TheoreticalGrowthRateComputer
from src.log_wealth_computer.log_wealth_computer import LogWealthComputer
from src.optimal_strategy.interface import OptimalStrategy
from src.plots.boxplots import plot_grow_rate_comparison_boxplots
from src.plots.debug_plots import plot_ito_path_of_X_Y, plot_log_wealth
from src.plots.delta_lambda_star_lambda_hat import DeltaLambdaStarLambdaHatComparer
from src.plots.y_slices import generate_y_slice_plot
from src.stochastic_differential_equations.worst_case_measure.hat_interface import (
    SDEInterfaceHatWorstCaseMeasure,
)
from src.stochastic_differential_equations.worst_case_measure.star_interface import (
    SDEInterfaceWorstCaseMeasure,
)
from src.tiny_types.time_grid import EquallySpacedTimeGrid
from src.tiny_types.time_horizon import TimeHorizon

logger = logging.getLogger(__name__)


class StrategyComparer:
    def __init__(
        self,
        theta_star: OptimalStrategy,
        theta_hat: OptimalStrategy,
    ) -> None:
        self.theta_star = theta_star
        self.theta_hat = theta_hat

    def generate_y_slice_plot(
        self,
        output_path: Path,
        x_values: np.ndarray,
        y_values: np.ndarray,
        theta_hat_upper_limit: float | None = None,
        theta_hat_lower_limit: float | None = None,
        duplicate_theta_hat_on_separate_subplot: bool = False,
    ):
        logger.info("Generating y-slice plot of theta_star compared to theta_hat. ")
        generate_y_slice_plot(
            x_values=x_values,
            y_values=y_values,
            theta_star=self.theta_star,
            theta_hat=self.theta_hat,
            theta_hat_lower_limit=theta_hat_lower_limit,
            theta_hat_upper_limit=theta_hat_upper_limit,
            duplicate_theta_hat_on_separate_subplot=duplicate_theta_hat_on_separate_subplot,
            output_path=output_path,
        )


class ExampleRunner:
    def __init__(
        self,
        sde_under_P_star: SDEInterfaceWorstCaseMeasure,
        sde_under_P_hat: SDEInterfaceHatWorstCaseMeasure,
        theta_star: OptimalStrategy,
        theta_hat: OptimalStrategy,
        lambda_star_computer: TheoreticalGrowthRateComputer,
        lambda_hat_computer: TheoreticalGrowthRateComputer,
        lambda_mix_computer: TheoreticalGrowthRateComputer,
        delta_lambda_star_lambda_hat_comparer: (
            DeltaLambdaStarLambdaHatComparer | None
        ) = None,
    ):
        self.sde_under_P_star = sde_under_P_star
        self.sde_under_P_hat = sde_under_P_hat

        self.theta_star = theta_star
        self.growth_rate_computer_theta_star = EmpiricalGrowthRateComputer(
            trading_strategy=self.theta_star
        )

        self.theta_hat = theta_hat
        self.growth_rate_computer_theta_hat = EmpiricalGrowthRateComputer(
            trading_strategy=self.theta_hat
        )

        self.lambda_star_computer = lambda_star_computer
        self.lambda_hat_computer = lambda_hat_computer
        self.lambda_mix_computer = lambda_mix_computer

        self.delta_lambda_star_lambda_hat_comparer = (
            delta_lambda_star_lambda_hat_comparer
        )

        self.strategy_comparer = StrategyComparer(
            theta_star=self.theta_star,
            theta_hat=self.theta_hat,
        )

    def run(
        self,
        n_samples: int,
        time_grid: EquallySpacedTimeGrid,
        time_horizons: list[TimeHorizon],
        time_horizons_subset_for_boxplot: list[TimeHorizon],
        output_path: Path,
        x_values_for_slice_plot: np.ndarray,
        y_values_for_slice_plot: np.ndarray,
        theta_hat_upper_limit: float | None = None,
        theta_hat_lower_limit: float | None = None,
        duplicate_theta_hat_y_slice_on_separate_subplot: bool = False,
        debug_mode: bool = False,
    ):
        self.strategy_comparer.generate_y_slice_plot(
            output_path,
            x_values=x_values_for_slice_plot,
            y_values=y_values_for_slice_plot,
            theta_hat_lower_limit=theta_hat_lower_limit,
            theta_hat_upper_limit=theta_hat_upper_limit,
            duplicate_theta_hat_on_separate_subplot=duplicate_theta_hat_y_slice_on_separate_subplot,
        )
        logger.info("Simulating MC samples under worst case measures. ")
        mc_samples_P_star = self.sde_under_P_star.simulate(
            n_samples=n_samples,
            time_grid=time_grid,
        )
        mc_samples_P_hat = self.sde_under_P_hat.simulate(
            n_samples=n_samples,
            time_grid=time_grid,
        )
        logger.info("Computing theoretical optimal growth rates. ")
        lambda_star = self.lambda_star_computer.compute()
        lambda_hat = self.lambda_hat_computer.compute()
        lambda_mix = self.lambda_mix_computer.compute()
        logger.info("Computing empirical growth rates of theta_star under P_star. ")
        mc_growth_rates_theta_star_under_P_star = self.growth_rate_computer_theta_star.compute_along_ito_paths_for_set_of_time_horizons(  # noqa: E501
            time_horizons=time_horizons,
            ito_paths=mc_samples_P_star,
        )
        mc_growth_rates_theta_star_under_P_star.plot_convergence_figure(
            lambda_star=lambda_star,
            lambda_hat=lambda_hat,
            name=r"$\vartheta^*$ under $\mathbb{P}^*$. ",
            output_path=output_path,
        )
        logger.info("Computing empirical growth rates of theta_star under P_hat. ")
        mc_growth_rates_theta_star_under_P_hat = self.growth_rate_computer_theta_star.compute_along_ito_paths_for_set_of_time_horizons(  # noqa: E501
            time_horizons=time_horizons,
            ito_paths=mc_samples_P_hat,
        )
        mc_growth_rates_theta_star_under_P_hat.plot_convergence_figure(
            lambda_star=lambda_star,
            lambda_hat=lambda_hat,
            name=r"$\vartheta^*$ under $\widehat{\mathbb{P}}$",
            output_path=output_path,
        )
        logger.info("Computing empirical growth rates of theta_hat under P_star. ")
        mc_growth_rates_theta_hat_under_P_star = self.growth_rate_computer_theta_hat.compute_along_ito_paths_for_set_of_time_horizons(  # noqa: E501
            time_horizons=time_horizons, ito_paths=mc_samples_P_star
        )
        mc_growth_rates_theta_hat_under_P_star.plot_convergence_figure(
            lambda_star=lambda_star,
            lambda_hat=lambda_hat,
            name=r"$\widehat{\vartheta}$ under $\mathbb{P}^*$",
            output_path=output_path,
        )
        logger.info("Computing empirical growth rates of theta_hat under P_hat. ")
        mc_growth_rates_theta_hat_under_P_hat = self.growth_rate_computer_theta_hat.compute_along_ito_paths_for_set_of_time_horizons(  # noqa: E501
            time_horizons=time_horizons,
            ito_paths=mc_samples_P_hat,
        )
        mc_growth_rates_theta_hat_under_P_hat.plot_convergence_figure(
            lambda_star=lambda_star,
            lambda_hat=lambda_hat,
            name=r"$\widehat{\vartheta}$ under $\widehat{\mathbb{P}}$",
            output_path=output_path,
        )
        logger.info("Generating comparison boxplots. ")
        plot_grow_rate_comparison_boxplots(
            mc_growth_rates_theta_star_under_P_star=mc_growth_rates_theta_star_under_P_star,
            mc_growth_rates_theta_star_under_P_hat=mc_growth_rates_theta_star_under_P_hat,
            mc_growth_rates_theta_hat_under_P_star=mc_growth_rates_theta_hat_under_P_star,
            mc_growth_rates_theta_hat_under_P_hat=mc_growth_rates_theta_hat_under_P_hat,
            time_horizons=time_horizons_subset_for_boxplot,
            lambda_star=lambda_star,
            lambda_hat=lambda_hat,
            lambda_mix=lambda_mix,
            output_path=output_path,
        )
        if self.delta_lambda_star_lambda_hat_comparer:
            self.delta_lambda_star_lambda_hat_comparer.plot(
                output_path=output_path,
            )

        if debug_mode:
            plot_ito_path_of_X_Y(
                ito_path=mc_samples_P_star,
                n_to_plot=20,
                name=r"$\mathbb{P}^*$",
                output_path=output_path,
            )
            plot_ito_path_of_X_Y(
                ito_path=mc_samples_P_hat,
                n_to_plot=20,
                name=r"$\widehat{\mathbb{P}}$",
                output_path=output_path,
            )
            log_wealth_theta_star_under_P_star = LogWealthComputer(
                trading_strategy=self.theta_star
            ).compute_along_ito_paths(ito_paths=mc_samples_P_star)
            log_wealth_theta_star_under_P_hat = LogWealthComputer(
                trading_strategy=self.theta_star
            ).compute_along_ito_paths(ito_paths=mc_samples_P_hat)
            log_wealth_theta_hat_under_P_star = LogWealthComputer(
                trading_strategy=self.theta_hat
            ).compute_along_ito_paths(ito_paths=mc_samples_P_star)
            log_wealth_theta_hat_under_P_hat = LogWealthComputer(
                trading_strategy=self.theta_hat
            ).compute_along_ito_paths(ito_paths=mc_samples_P_hat)
            plot_log_wealth(
                ito_paths=log_wealth_theta_star_under_P_star,
                lambda_star=lambda_star,
                lambda_hat=lambda_hat,
                n_to_plot=20,
                name=r"$\vartheta^*$ under $\mathbb{P}^*$",
                output_path=output_path,
            )
            plot_log_wealth(
                ito_paths=log_wealth_theta_star_under_P_hat,
                lambda_star=lambda_star,
                lambda_hat=lambda_hat,
                n_to_plot=20,
                name=r"$\vartheta^*$ under $\widehat{\mathbb{P}}$",
                output_path=output_path,
            )
            plot_log_wealth(
                ito_paths=log_wealth_theta_hat_under_P_star,
                lambda_star=lambda_star,
                lambda_hat=lambda_hat,
                n_to_plot=20,
                name=r"$\widehat{\vartheta}$ under $\mathbb{P}^*$",
                output_path=output_path,
            )
            plot_log_wealth(
                ito_paths=log_wealth_theta_hat_under_P_hat,
                lambda_star=lambda_star,
                lambda_hat=lambda_hat,
                n_to_plot=20,
                name=r"$\widehat{\vartheta}$ under $\widehat{mathbb{P}}$",
                output_path=output_path,
            )
