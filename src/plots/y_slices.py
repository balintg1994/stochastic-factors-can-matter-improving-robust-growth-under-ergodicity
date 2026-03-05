import logging
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from src.optimal_strategy.interface import OptimalStrategy

logger = logging.getLogger(__name__)


def generate_y_slice_plot(
    x_values: np.ndarray,
    y_values: np.ndarray,
    theta_star: OptimalStrategy,
    theta_hat: OptimalStrategy,
    output_path: Path,
    duplicate_theta_hat_on_separate_subplot: bool = False,
    theta_hat_upper_limit: float | None = None,
    theta_hat_lower_limit: float | None = None,
) -> None:
    if (
        theta_hat_lower_limit or theta_hat_upper_limit
    ) and not duplicate_theta_hat_on_separate_subplot:
        msg = "The theoretical lower and upper limits for theta_hat are only supported when 'duplicate_theta_hat_on_separate_subplot' = True. "  # noqa: E501
        raise ValueError(msg)

    ncols = 2 if not duplicate_theta_hat_on_separate_subplot else 3
    width_ratios = (
        [1.0, 0.05, 1.0] if duplicate_theta_hat_on_separate_subplot else [1.0, 0.05]
    )
    figsize = (12, 6) if not duplicate_theta_hat_on_separate_subplot else (18, 6)

    fig, ax = plt.subplots(
        nrows=1,
        ncols=ncols,
        figsize=figsize,
        gridspec_kw={
            "width_ratios": width_ratios,
            "wspace": 0.05,
        },
        squeeze=False,
        dpi=600,
        constrained_layout=True,
    )

    norm = mpl.colors.Normalize(vmin=min(y_values), vmax=max(y_values))
    colormap = mpl.cm.viridis
    for _y in y_values:
        ax[0][0].plot(
            x_values,
            theta_star(x_values, np.full_like(x_values, _y)),
            alpha=0.4,
            color=colormap(norm(_y)),
        )

    sm = mpl.cm.ScalarMappable(
        norm=norm,
        cmap=colormap,
    )
    cbar = plt.colorbar(sm, cax=ax[0][1])
    cbar.set_label(r"$y$ value", labelpad=10)

    theta_hat_values = theta_hat(x_values, None)
    ax[0][0].plot(
        x_values,
        theta_hat_values,
        linestyle="--",
        linewidth=1.8,
        color="limegreen",
    )
    if duplicate_theta_hat_on_separate_subplot:
        ax[0][2].plot(
            x_values,
            theta_hat_values,
            color="limegreen",
        )
        if theta_hat_lower_limit:
            ax[0][2].axhline(
                theta_hat_lower_limit,
                color=".6",
                dashes=(2, 2),
            )
        if theta_hat_upper_limit:
            ax[0][2].axhline(
                theta_hat_upper_limit,
                color=".6",
                dashes=(2, 2),
            )

    holdings_axes = [ax[0][0]]
    if duplicate_theta_hat_on_separate_subplot:
        holdings_axes.append(ax[0][2])
    for _ax in holdings_axes:
        _ax.set_xlabel(r"$x$")
        _ax.set_ylabel("Holdings", labelpad=5)
    plt.savefig(output_path / "y_slices.pdf", bbox_inches="tight")
