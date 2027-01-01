"""Return statistics. Inputs and results are float64: these are estimates, not accounting.

Returns are simple returns (0.01 is +1%), because simple returns add up across positions:
the portfolio return is the weighted sum of position returns. Log returns do not do that.
"""

import datetime as dt
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from risk.errors import RiskInputError

type Floats = npt.NDArray[np.float64]

TRADING_DAYS = 252
# A spread this small relative to the values is rounding noise of a constant series.
CONSTANT_TOLERANCE = 1e-12


def portfolio_returns(returns: pd.DataFrame, weights: Sequence[float]) -> pd.Series:
    """Returns of a portfolio that has the same weights on every day.

    The weights are fractions of net asset value. They do not have to sum to 1: the rest is cash
    with a return of zero.
    """
    values = returns.to_numpy(dtype=np.float64)
    return pd.Series((values * np.asarray(weights)).sum(axis=1), index=returns.index)


def sample_std(values: Floats) -> float:
    """Standard deviation with n - 1. Exactly 0.0 for a constant series."""
    if len(values) < 2:
        raise RiskInputError("a standard deviation needs at least two returns")
    std = float(np.std(values, ddof=1))
    return 0.0 if std <= CONSTANT_TOLERANCE * max(1.0, float(np.abs(values).max())) else std


def annualised_volatility(returns: Floats) -> float:
    return sample_std(returns) * math.sqrt(TRADING_DAYS)


def beta(returns: Floats, benchmark: Floats) -> float | None:
    """Slope of the regression on the benchmark. None if the benchmark never moved."""
    if sample_std(benchmark) == 0.0:
        return None
    centred = benchmark - benchmark.mean()
    return float(((returns - returns.mean()) * centred).sum() / (centred * centred).sum())


def correlation(first: Floats, second: Floats) -> float | None:
    """Pearson correlation. None if one of the series is constant."""
    spread = sample_std(first) * sample_std(second)
    if spread == 0.0:
        return None
    covariance = ((first - first.mean()) * (second - second.mean())).sum() / (len(first) - 1)
    return float(np.clip(covariance / spread, -1.0, 1.0))


@dataclass(frozen=True)
class Drawdown:
    """The largest fall from a peak, as a positive fraction of the peak."""

    depth: float
    peak: dt.date
    trough: dt.date
    recovered: dt.date | None


def value_path(start: dt.date, returns: pd.Series) -> pd.Series:
    """Growth of 1.0 from `start`."""
    path = np.concatenate([[1.0], np.cumprod(1.0 + returns.to_numpy(dtype=np.float64))])
    if path.min() <= 0.0:
        raise RiskInputError("with these weights the portfolio loses its whole value in the past")
    return pd.Series(path, index=[start, *returns.index])


def drawdowns(path: pd.Series) -> pd.Series:
    """Distance below the running peak on each date, zero or negative."""
    return path / path.cummax() - 1.0


def max_drawdown(path: pd.Series) -> Drawdown:
    below = drawdowns(path).to_numpy(dtype=np.float64)
    values = path.to_numpy(dtype=np.float64)
    trough = int(below.argmin())
    peak = int(values[: trough + 1].argmax())
    after = np.flatnonzero(values[trough:] >= values[peak])
    recovered = path.index[trough + int(after[0])] if len(after) else None
    return Drawdown(float(-below[trough]), path.index[peak], path.index[trough], recovered)


@dataclass(frozen=True)
class Concentration:
    """Computed from absolute position values, so a short counts like a long. Without cash."""

    largest: float
    top_three: float
    herfindahl: float

    @property
    def effective_positions(self) -> float:
        """The number of equal positions that would give the same index."""
        return 1.0 / self.herfindahl


def concentration(values: Sequence[float]) -> Concentration:
    sizes = np.sort(np.abs(np.asarray(values, dtype=np.float64)))[::-1]
    shares = sizes / sizes.sum()
    return Concentration(float(shares[0]), float(shares[:3].sum()), float((shares**2).sum()))
