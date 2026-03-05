import logging
from pathlib import Path

import matplotlib.pyplot as plt

from src.plots.constants import (
    COLOR_LAMBDA_HAT,
    COLOR_LAMBDA_STAR,
    LAMBDA_HAT_NAME,
    LAMBDA_STAR_NAME,
)
from src.stochastic_differential_equations.interface import (
    TimeSeriesPaths,
)
from src.utilities.filename_converter import convert_to_safe_filename

plt.style.use("ggplot")

logger = logging.getLogger(__name__)


def plot_ito_path_of_X_Y(
    ito_path: TimeSeriesPaths,
    output_path: Path,
    name: str,
    n_to_plot: int = 10,
    **kwargs,
):
    mc_samples = ito_path.mc_samples
    time_grid = ito_path.time_grid.values

    n_samples, n_time_steps, dim = mc_samples.shape
    if not dim == 2:
        msg = "Expected Monte Carlo simulations from a two-dimensional ito process. The ito path is expected to have shape [n_samples, n_time_steps, 2]. "  # noqa: E501
        raise ValueError(msg)

    if n_to_plot > n_samples:
        msg = f"Only {n_samples} Monte Carlo samples available. Only plotting {n_samples} paths instead of the {n_to_plot} requested. "  # noqa: E501
        logger.warning(msg)
        n_to_plot = min(n_to_plot, n_samples)

    fig, ax = plt.subplots(nrows=2, ncols=1, figsize=(12, 6))
    for i in range(n_to_plot):
        paths = mc_samples[i]
        x_path = paths[:, 0]
        y_path = paths[:, 1]
        ax[0].plot(time_grid, x_path, **kwargs)
        ax[0].set_title(r"$X$")
        ax[1].plot(time_grid, y_path, **kwargs)
        ax[1].set_title(r"$Y$")

    plt.grid(True)
    plt.suptitle(f"Monte Carlo samples of Z = (X, Y) under {name}. ")
    safe_filename = convert_to_safe_filename(name)
    fig.savefig(output_path / Path(safe_filename + "_Z_paths.pdf"), bbox_inches="tight")


def plot_log_wealth(
    ito_paths: TimeSeriesPaths,
    output_path: Path,
    name: str,
    lambda_star: float | None = None,
    lambda_hat: float | None = None,
    n_to_plot: int = 10,
    **kwargs,
) -> None:
    mc_samples = ito_paths.mc_samples
    time_grid = ito_paths.time_grid.values

    n_samples, n_time_steps = mc_samples.shape

    if n_to_plot > n_samples:
        msg = f"Only {n_samples} Monte Carlo samples available. Only plotting {n_samples} paths instead of the {n_to_plot} requested. "  # noqa: E501
        logger.warning(msg)
        n_to_plot = min(n_to_plot, n_samples)

    fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(12, 6))
    for i in range(n_to_plot):
        path = mc_samples[i]
        ax.plot(time_grid, path, **kwargs)

    if lambda_star:
        ax.plot(
            time_grid,
            lambda_star * time_grid,
            linestyle="--",
            color=COLOR_LAMBDA_STAR,
            label=rf"Theoretical Optimal Growth Rate ${LAMBDA_STAR_NAME}$ ({round(lambda_star, 5)})",  # noqa: E501
        )
        fig.legend(loc="lower right")

    if lambda_hat:
        ax.plot(
            time_grid,
            lambda_hat * time_grid,
            linestyle="--",
            color=COLOR_LAMBDA_HAT,
            label=rf"Theoretical Optimal Growth Rate ${LAMBDA_HAT_NAME}$ ({round(lambda_hat, 5)})",  # noqa: E501
        )

    plt.grid(True)
    plt.xlabel("Time Horizon (in years)")
    plt.ylabel("Log Wealth")
    plt.title(f"Empirical Log Wealth Process of {name}. ")
    safe_filename = convert_to_safe_filename(name)
    fig.savefig(
        output_path / Path(safe_filename + "_log_wealth.pdf"), bbox_inches="tight"
    )
