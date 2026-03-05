import argparse

import numpy as np
from scipy.stats import multivariate_normal

from src.covariance.strategy.covariance_constant import CovarianceConstant
from src.domain.builder import DomainBuilder
from src.domain.domain import Domain
from src.domain.interval import Interval
from src.examples.constants import (
    DEFAULT_BASE_PATH,
    DEFAULT_RNG,
    N_SAMPLES,
    TIME_GRID,
    TIME_HORIZONS,
)
from src.examples.gaussian.optimal_strategies.theta_hat import (
    GaussianAHat,
    GaussianThetaHatStrategy,
)
from src.examples.gaussian.optimal_strategies.theta_star import (
    GaussianThetaStarStrategy,
)
from src.examples.gaussian.parameters import (
    BETA_X,
    C_X,
    C_XY,
    C_Y,
    D_LEFT,
    D_RIGHT,
    E_LEFT,
    E_RIGHT,
    SIGMA_X,
    SIGMA_XY,
    SIGMA_Y,
)
from src.examples.gaussian.theoretical_growth_rates import (
    GaussianLambdaHatComputerAnalytical,
    GaussianLambdaMixComputerAnalytical,
    GaussianLambdaStarComputerAnalytical,
)
from src.examples.gaussian.worst_case_measures.hat.sde import GaussianSDEHat
from src.examples.gaussian.worst_case_measures.star.sde import GaussianSDE
from src.examples.orchestrators import ExampleRunner
from src.plots.delta_lambda_star_lambda_hat import (
    GaussianDeltaLambdaStarLambdaHatComparer,
)
from src.tiny_types.mean_vector import MeanVector
from src.tiny_types.time_grid import EquallySpacedTimeGrid
from src.utilities.output_directory_factory import OutputDirectoryFactory

argument_parser = argparse.ArgumentParser()
argument_parser.add_argument(
    "debug_mode",
    type=bool,
    default=False,
    help="Run the code in debug mode (with extra plots). ",
)
args = argument_parser.parse_args()

rng = np.random.default_rng(DEFAULT_RNG)

# Input variables
#######################################

E_domain = Interval(E_LEFT, E_RIGHT)
D_domain = Interval(D_LEFT, D_RIGHT)
domain: Domain = (
    DomainBuilder().set_up_E_domain(E_domain).set_up_D_domain(D_domain).build()
)

C = CovarianceConstant(
    X=C_X,
    XY=C_XY,
    Y=C_Y,
)
Sigma = CovarianceConstant(
    X=SIGMA_X,
    XY=SIGMA_XY,
    Y=SIGMA_Y,
)
ergodic_distribution = multivariate_normal(
    mean=MeanVector(X=0.0, Y=0.0).to_numpy(),
    cov=Sigma.evaluate(None, None).to_numpy(),
)
ergodic_density = ergodic_distribution.pdf


initial_x, initial_y = ergodic_distribution.rvs(1)
sde_under_P_star = GaussianSDE(
    initial_X=initial_x,
    initial_Y=initial_y,
    Sigma=Sigma,
    matrix_C=C,
    beta_X=BETA_X,
)
sde_under_P_hat = GaussianSDEHat(
    initial_X=initial_x,
    initial_Y=initial_y,
    Sigma=Sigma,
    matrix_C=C,
)

theta_star = GaussianThetaStarStrategy(
    C=C,
    Sigma=Sigma,
    beta_X=BETA_X,
)
theta_hat = GaussianThetaHatStrategy(
    Sigma=Sigma,
)

A_hat = GaussianAHat(
    matrix_C=C,
    Sigma=Sigma,
)

##############################

runner = ExampleRunner(
    sde_under_P_star=sde_under_P_star,
    sde_under_P_hat=sde_under_P_hat,
    theta_star=theta_star,
    theta_hat=theta_hat,
    lambda_star_computer=GaussianLambdaStarComputerAnalytical(
        matrix_C=C,
        Sigma=Sigma,
        beta_X=BETA_X,
    ),
    lambda_hat_computer=GaussianLambdaHatComputerAnalytical(
        matrix_C=C,
        Sigma=Sigma,
    ),
    lambda_mix_computer=GaussianLambdaMixComputerAnalytical(
        matrix_C=C,
        Sigma=Sigma,
        beta_X=BETA_X,
    ),
    delta_lambda_star_lambda_hat_comparer=GaussianDeltaLambdaStarLambdaHatComparer(
        Sigma=Sigma,
        c_rho=C_XY / np.sqrt(C_X * C_Y),
        beta_X=BETA_X,
    ),
)

output_directory_factory = OutputDirectoryFactory()
output_path = output_directory_factory.extend_path_with_current_time(
    DEFAULT_BASE_PATH / "gaussian"
)
output_directory_factory.create(output_path)
runner.run(
    n_samples=N_SAMPLES,
    time_grid=EquallySpacedTimeGrid(TIME_GRID),
    time_horizons=TIME_HORIZONS,
    time_horizons_subset_for_boxplot=[10, 20, 30],
    debug_mode=args.debug_mode,
    output_path=output_path,
    x_values_for_slice_plot=np.linspace(-2, 2, 100),
    y_values_for_slice_plot=np.linspace(-2, 2, 11),
)
