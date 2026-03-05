from pathlib import Path

import numpy as np

TIME_HORIZONS = [
    0.25,
    0.5,
    1,
    5,
    10,
    15,
    20,
    25,
    30,
]
N_DAYS_PER_YEAR = 256
N_TIME_STEPS = N_DAYS_PER_YEAR * TIME_HORIZONS[-1] + 1
DT = 1.0 / N_TIME_STEPS
TIME_GRID = np.linspace(0, TIME_HORIZONS[-1] + DT, N_TIME_STEPS)

N_SAMPLES = 10_000

DEFAULT_RNG = 786

DEFAULT_BASE_PATH = Path("./results/")
