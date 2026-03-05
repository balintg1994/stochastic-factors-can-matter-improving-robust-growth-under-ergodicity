import numpy as np
from scipy.stats import multivariate_t

from src.covariance.strategy.covariance_constant import CovarianceConstant
from src.examples.constants import DEFAULT_BASE_PATH
from src.examples.orchestrators import StrategyComparer
from src.examples.student_t.optimal_strategies.theta_hat import StudentTThetaHatStrategy
from src.examples.student_t.optimal_strategies.theta_star import (
    StudentTThetaStarStrategy,
)
from src.examples.student_t.parameters import (
    C_X,
    C_XY,
    C_Y,
    DEGREES_OF_FREEDOM,
    SIGMA_X,
    SIGMA_XY,
    SIGMA_Y,
)
from src.tiny_types.mean_vector import MeanVector
from src.utilities.output_directory_factory import OutputDirectoryFactory

# Experiment dependent input variables
#######################################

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
ergodic_distribution = multivariate_t(
    loc=MeanVector(X=0.0, Y=0.0).to_numpy(),
    shape=Sigma.evaluate(None, None).to_numpy(),
    df=DEGREES_OF_FREEDOM,
)
ergodic_density = ergodic_distribution.pdf

theta_star = StudentTThetaStarStrategy(
    C=C,
    Sigma=Sigma,
    ergodic_density=ergodic_density,
    degrees_of_freedom=DEGREES_OF_FREEDOM,
)
theta_hat = StudentTThetaHatStrategy(
    Sigma=Sigma,
    degrees_of_freedom=DEGREES_OF_FREEDOM,
)

###############################

runner = StrategyComparer(theta_star=theta_star, theta_hat=theta_hat)
output_directory_factory = OutputDirectoryFactory()
output_path = output_directory_factory.extend_path_with_current_time(
    DEFAULT_BASE_PATH / "student_t"
)
output_directory_factory.create(output_path)
runner.generate_y_slice_plot(
    output_path=output_path,
    x_values=np.linspace(-2, 2, 100),
    y_values=np.linspace(-3, 3, 11),
)
