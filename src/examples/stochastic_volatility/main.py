import numpy as np

from src.examples.constants import DEFAULT_BASE_PATH
from src.examples.orchestrators import StrategyComparer
from src.examples.stochastic_volatility.optimal_strategies.theta_hat import (
    StochasticVolatilityThetaHatStrategy,
)
from src.examples.stochastic_volatility.optimal_strategies.theta_star import (
    StochasticVolatilityThetaStarStrategy,
)
from src.examples.stochastic_volatility.parameters import DEFAULT_PARAMETERS
from src.utilities.output_directory_factory import OutputDirectoryFactory

# Experiment dependent input variables
#######################################

theta_star = StochasticVolatilityThetaStarStrategy(
    sigma=DEFAULT_PARAMETERS.sigma,
    rho=DEFAULT_PARAMETERS.rho,
    kappa=DEFAULT_PARAMETERS.kappa,
    nu=DEFAULT_PARAMETERS.nu,
)
theta_hat = StochasticVolatilityThetaHatStrategy(
    alpha=DEFAULT_PARAMETERS.alpha,
    beta=DEFAULT_PARAMETERS.beta,
)
theta_hat_lower_limit = -(DEFAULT_PARAMETERS.alpha**2) / (
    np.sqrt(2) * DEFAULT_PARAMETERS.beta ** (3 / 2)
)
theta_hat_upper_limit = -theta_hat_lower_limit

##############################

runner = StrategyComparer(
    theta_star=theta_star,
    theta_hat=theta_hat,
)
output_directory_factory = OutputDirectoryFactory()
output_path = output_directory_factory.extend_path_with_current_time(
    DEFAULT_BASE_PATH / "stochastic_volatility"
)
output_directory_factory.create(output_path)
runner.generate_y_slice_plot(
    x_values=np.linspace(-0.4, 0.4, 100),
    y_values=np.linspace(0.0225, 0.0575, 11),
    theta_hat_lower_limit=theta_hat_lower_limit,
    theta_hat_upper_limit=theta_hat_upper_limit,
    duplicate_theta_hat_on_separate_subplot=True,
    output_path=output_path,
)
