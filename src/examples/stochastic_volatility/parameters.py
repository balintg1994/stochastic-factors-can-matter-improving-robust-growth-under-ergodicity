from dataclasses import dataclass

# E_LEFT = -np.inf
# E_RIGHT = np.inf
#
# D_LEFT = -np.inf
# D_RIGHT = np.inf


@dataclass
class Correlation:
    value: float

    def __post_init__(self):
        self._ensure_valid_correlation()

    def _ensure_valid_correlation(self):
        valid_correlation = self.value <= 1 and self.value >= -1
        if not valid_correlation:
            msg = f"The correlation parameter must be between -1 and 1. Received {self.value}. "  # noqa: E501
            raise ValueError(msg)


@dataclass
class StochasticVolatilityParameters:
    rho: Correlation
    kappa: float
    nu: float
    sigma: float

    def __post_init__(self):
        self._ensure_feller_condition()

    @property
    def alpha(self):
        return (2 * self.kappa * self.nu) / (self.sigma**2)

    @property
    def beta(self):
        return (2 * self.kappa) / (self.sigma**2)

    def _ensure_feller_condition(self):
        feller_condition = 2 * self.kappa * self.nu >= self.sigma**2
        if not feller_condition:
            msg = "The parameters must satisfy the Feller condition '2 * kappa * nu >= sigma ** 2. "  # noqa: E501
            raise ValueError(msg)


DEFAULT_PARAMETERS = StochasticVolatilityParameters(
    rho=Correlation(0.0),
    kappa=5.0,
    nu=0.04,
    sigma=0.6,
)
