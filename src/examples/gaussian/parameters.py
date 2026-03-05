import numpy as np

E_LEFT = -np.inf
E_RIGHT = np.inf

D_LEFT = -np.inf
D_RIGHT = np.inf

C_X = 0.04
C_Y = 0.0225
C_XY = 0.0

SIGMA_X = 0.035
SIGMA_Y = 0.0225
SIGMA_XY = 0.015

# The above choices imply
# kappa_X = 1 and
# kappa_Y = 0.5,
# see equation (39) from our paper.

BETA_X = 0.0
