"""One-day value at risk (VaR), expected shortfall (ES) and the VaR backtest. Float64.

Sign convention: VaR and ES are losses, written as positive fractions of net asset value.
A negative value means that even the tail was a gain. It is not floored at zero.
"""

import datetime as dt
import math
from dataclasses import dataclass
from decimal import ROUND_CEILING, Decimal
from enum import StrEnum
from statistics import NormalDist

import numpy as np
import pandas as pd

from risk.errors import RiskInputError
from risk.metrics import Floats, sample_std

KUPIEC_SIGNIFICANCE = 0.05


class Method(StrEnum):
    HISTORICAL = "historical"
    PARAMETRIC = "parametric"


def tail_size(observations: int, confidence: Decimal) -> Decimal:
    """Number of observations in the tail, n * (1 - confidence), as an exact decimal.

    In binary floating point 100 * (1 - 0.95) is slightly more than 5, and rounding it up would
    select the sixth worst return instead of the fifth.
    """
    return observations * (1 - confidence)


def historical_var(returns: Floats, confidence: Decimal) -> float:
    """The k-th worst return with k = ceil(n * (1 - confidence)). No interpolation.

    This is the inverse of the empirical distribution function (type 1 quantile).
    """
    if len(returns) == 0:
        raise RiskInputError("VaR needs at least one return")
    k = int(tail_size(len(returns), confidence).to_integral_value(ROUND_CEILING))
    return -float(np.partition(returns, k - 1)[k - 1])


def historical_es(returns: Floats, confidence: Decimal) -> float:
    """Average loss in the worst (1 - confidence) share of the returns.

    If that share is not a whole number of returns, the last one counts with its fraction.
    """
    if len(returns) == 0:
        raise RiskInputError("expected shortfall needs at least one return")
    tail = tail_size(len(returns), confidence)
    whole = int(tail)
    worst = np.sort(returns)[: whole + 1]
    total = float(worst[:whole].sum())
    if tail > whole:
        total += float(tail - whole) * float(worst[whole])
    return -total / float(tail)


def parametric_var(returns: Floats, confidence: Decimal) -> float:
    """VaR of a normal distribution with the sample mean and standard deviation."""
    z = NormalDist().inv_cdf(float(confidence))
    return z * sample_std(returns) - float(returns.mean())


def parametric_es(returns: Floats, confidence: Decimal) -> float:
    normal = NormalDist()
    density = normal.pdf(normal.inv_cdf(float(confidence)))
    return sample_std(returns) * density / float(1 - confidence) - float(returns.mean())


def value_at_risk(returns: Floats, confidence: Decimal, method: Method) -> float:
    estimate = historical_var if method is Method.HISTORICAL else parametric_var
    return estimate(returns, confidence)


@dataclass(frozen=True)
class Kupiec:
    """Kupiec's proportion-of-failures test."""

    statistic: float
    p_value: float

    @property
    def rejected(self) -> bool:
        return self.p_value < KUPIEC_SIGNIFICANCE


def kupiec(days: int, exceptions: int, confidence: Decimal) -> Kupiec:
    """Is the observed exception rate compatible with 1 - confidence?

    The likelihood ratio is compared with a chi-squared distribution with one degree of freedom.
    """
    if days < 1 or not 0 <= exceptions <= days:
        raise ValueError("needs at least one day and 0 <= exceptions <= days")

    def log_likelihood(rate: float) -> float:
        # A term with zero occurrences is zero, also where the logarithm is infinite.
        hits = exceptions * math.log(rate) if exceptions else 0.0
        misses = (days - exceptions) * math.log1p(-rate) if exceptions < days else 0.0
        return hits + misses

    expected = log_likelihood(float(1 - confidence))
    observed = log_likelihood(exceptions / days)
    statistic = max(0.0, -2.0 * (expected - observed))
    # Upper tail of chi-squared with one degree of freedom.
    return Kupiec(statistic, math.erfc(math.sqrt(statistic / 2.0)))


@dataclass(frozen=True)
class Backtest:
    method: Method
    confidence: Decimal
    window: int
    estimates: pd.Series  # VaR for each tested day, positive is a loss
    returns: pd.Series  # the return of the same day
    test: Kupiec

    @property
    def exceptions(self) -> tuple[dt.date, ...]:
        return tuple(self.returns.index[-self.returns > self.estimates])

    @property
    def days(self) -> int:
        return len(self.returns)

    @property
    def expected(self) -> float:
        return float(tail_size(self.days, self.confidence))


def rolling_var(returns: pd.Series, confidence: Decimal, method: Method, window: int) -> pd.Series:
    """VaR for day t from the `window` returns before t. Day t itself is not used."""
    values = returns.to_numpy(dtype=np.float64)
    estimates = [
        value_at_risk(values[day - window : day], confidence, method)
        for day in range(window, len(values))
    ]
    return pd.Series(estimates, index=returns.index[window:], dtype="float64")


def backtest(returns: pd.Series, confidence: Decimal, method: Method, window: int) -> Backtest:
    """Count the days on which the loss was larger than the VaR estimated before that day."""
    if len(returns) <= window:
        raise RiskInputError(f"the backtest needs more than {window} returns, got {len(returns)}")
    estimates = rolling_var(returns, confidence, method, window)
    tested = returns.iloc[window:]
    exceptions = int((-tested > estimates).sum())
    return Backtest(
        method, confidence, window, estimates, tested, kupiec(len(tested), exceptions, confidence)
    )
