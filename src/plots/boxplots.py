from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.legend_handler import HandlerLine2D, HandlerPatch
from matplotlib.patches import Patch

from src.growth_rate.empirical.growth_rates_by_time_horizon import (
    EmpiricalGrowthRatesByTimeHorizon,
)
from src.plots.constants import (
    LABEL_THETA_HAT_P_HAT,
    LABEL_THETA_HAT_P_STAR,
    LABEL_THETA_STAR_P_HAT,
    LABEL_THETA_STAR_P_STAR,
    LAMBDA_HAT_NAME,
    LAMBDA_STAR_NAME,
    P_HAT_NAME,
    THETA_STAR_NAME,
)
from src.tiny_types.time_horizon import TimeHorizon


def plot_grow_rate_comparison_boxplots(
    mc_growth_rates_theta_star_under_P_star: EmpiricalGrowthRatesByTimeHorizon,
    mc_growth_rates_theta_star_under_P_hat: EmpiricalGrowthRatesByTimeHorizon,
    mc_growth_rates_theta_hat_under_P_star: EmpiricalGrowthRatesByTimeHorizon,
    mc_growth_rates_theta_hat_under_P_hat: EmpiricalGrowthRatesByTimeHorizon,
    time_horizons: list[TimeHorizon],
    lambda_star: float,
    lambda_hat: float,
    lambda_mix: float,
    output_path: Path,
    show_outliers: bool = False,
):
    df = _convert_data_to_long_data_frame_format(
        mc_growth_rates_theta_star_under_P_star=mc_growth_rates_theta_star_under_P_star,
        mc_growth_rates_theta_star_under_P_hat=mc_growth_rates_theta_star_under_P_hat,
        mc_growth_rates_theta_hat_under_P_star=mc_growth_rates_theta_hat_under_P_star,
        mc_growth_rates_theta_hat_under_P_hat=mc_growth_rates_theta_hat_under_P_hat,
        time_horizons=time_horizons,
    )

    fig, ax = plt.subplots(figsize=(16, 9), constrained_layout=True)
    palette = sns.color_palette("Greens", n_colors=len(time_horizons))
    sns.boxplot(
        ax=ax,
        data=df,
        x="strategy/measure",
        y="value",
        hue="time_horizon",
        palette=palette,
        showmeans=True,
        meanprops={"color": "red", "linewidth": 1.2},
        legend=False,
        width=1 / len(time_horizons),
        medianprops={"visible": False},
        showfliers=show_outliers,
        gap=0.2,
    )
    handles_time_horizons = [
        Patch(facecolor=palette[i], label=f"{th} years")
        for i, th in enumerate(time_horizons)
    ]
    legend_time_horizons = ax.legend(
        handles=handles_time_horizons,
        title="Time Horizon",
        loc="upper right",
        bbox_to_anchor=(0.82, 1.0),
        frameon=False,
        fontsize=12,
        title_fontsize=14,
        handlelength=2.0,
        handleheight=1.0,
        labelspacing=0.4,
        borderaxespad=0.5,
        handler_map={patch: HandlerPatch() for patch in handles_time_horizons},
    )
    lambda_star_line = ax.axhline(
        lambda_star,
        color=".3",
        dashes=(2, 2),
        label=rf"${LAMBDA_STAR_NAME} = ${round(lambda_star, 5)}",
    )
    lambda_hat_line = ax.axhline(
        lambda_hat,
        color=".6",
        dashes=(2, 2),
        label=rf"${LAMBDA_HAT_NAME} = ${round(lambda_hat, 5)}",
    )
    lambda_mix_line = ax.axhline(
        lambda_mix,
        color=".6",
        dashes=(2, 2),
        label=rf"$g\left({THETA_STAR_NAME}, {P_HAT_NAME} \right) = ${round(lambda_mix, 5)}",  # noqa: E501
    )
    _ = ax.legend(
        handles=[lambda_star_line, lambda_hat_line, lambda_mix_line],
        title="Theoretical Growth Rates",
        loc="upper right",
        bbox_to_anchor=(1.0, 1.0),
        frameon=False,
        fontsize=12,
        title_fontsize=14,
        handlelength=2.0,
        handleheight=1.0,
        labelspacing=0.4,
        borderaxespad=0.5,
        handler_map={
            lambda_star_line: HandlerLine2D(numpoints=1),
            lambda_hat_line: HandlerLine2D(numpoints=1),
            lambda_mix_line: HandlerLine2D(numpoints=1),
        },
    )
    ax.add_artist(legend_time_horizons)
    ax.set_ylabel("Growth Rate", labelpad=4, fontsize=14)
    ax.set_xlabel("")
    ax.grid(axis="y", linestyle="--", alpha=0.2)
    ax.tick_params(axis="both", labelsize=14)
    plt.savefig(output_path / "comparison_boxplots.pdf", bbox_inches="tight")


def _convert_data_to_long_data_frame_format(
    mc_growth_rates_theta_star_under_P_star: EmpiricalGrowthRatesByTimeHorizon,
    mc_growth_rates_theta_star_under_P_hat: EmpiricalGrowthRatesByTimeHorizon,
    mc_growth_rates_theta_hat_under_P_star: EmpiricalGrowthRatesByTimeHorizon,
    mc_growth_rates_theta_hat_under_P_hat: EmpiricalGrowthRatesByTimeHorizon,
    time_horizons: list[TimeHorizon],
) -> pd.DataFrame:
    dfs = []
    for th in time_horizons:
        data = {
            LABEL_THETA_STAR_P_STAR: mc_growth_rates_theta_star_under_P_star.growth_rates[  # noqa: E501
                th
            ],
            LABEL_THETA_HAT_P_STAR: mc_growth_rates_theta_hat_under_P_star.growth_rates[  # noqa: E501
                th
            ],
            LABEL_THETA_HAT_P_HAT: mc_growth_rates_theta_hat_under_P_hat.growth_rates[  # noqa: E501
                th
            ],
            LABEL_THETA_STAR_P_HAT: mc_growth_rates_theta_star_under_P_hat.growth_rates[  # noqa: E501
                th
            ],
        }

        df = pd.DataFrame.from_dict(data)
        df["time_horizon"] = th
        df.index.name = "sample_id"
        df = df.reset_index().set_index(["sample_id", "time_horizon"])
        df.columns.name = "strategy/measure"
        dfs.append(df)

    return pd.concat(dfs).stack().to_frame("value")
