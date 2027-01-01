import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from risk import var
from risk.errors import RiskInputError
from risk.io import build_history
from risk.metrics import portfolio_returns
from risk.var import Method

from helpers import D, table

# -10%, -9%, ..., +9%, in an order that is not sorted.
TWENTY = np.array([(i * 7 % 20 - 10) / 100 for i in range(20)])


@pytest.mark.parametrize(
    ("confidence", "expected_var", "expected_es"),
    [
        ("0.95", 0.10, 0.10),  # tail 1: the worst return
        ("0.90", 0.09, 0.095),  # tail 2
        ("0.93", 0.09, (0.10 + 0.4 * 0.09) / 1.4),  # tail 1.4, k = 2
        ("0.99", 0.10, 0.10),  # tail 0.2, k = 1
    ],
)
def test_historical_by_hand(confidence, expected_var, expected_es):
    assert var.historical_var(TWENTY, D(confidence)) == pytest.approx(expected_var)
    assert var.historical_es(TWENTY, D(confidence)) == pytest.approx(expected_es)


def test_tail_size_is_exact():
    # In floats 100 * (1 - 0.95) is 5.000000000000004, which would select the sixth return.
    assert math.ceil(100 * (1 - 0.95)) == 6
    returns = -np.arange(1, 101) / 1000
    assert var.historical_var(returns, D("0.95")) == pytest.approx(0.096)


def test_parametric_by_hand():
    # Mean 0.01 and standard deviation 0.02. z = 1.644854, density(z) / 0.05 = 2.062713.
    returns = np.array([-0.01, 0.01, 0.03])
    assert var.parametric_var(returns, D("0.95")) == pytest.approx(0.02 * 1.644854 - 0.01)
    assert var.parametric_es(returns, D("0.95")) == pytest.approx(0.02 * 2.062713 - 0.01)


def test_gains_only_give_a_negative_var():
    returns = np.array([0.01, 0.02, 0.03])
    assert var.historical_var(returns, D("0.95")) == -0.01


returns_lists = st.lists(st.floats(-0.5, 0.5), min_size=2, max_size=300).map(np.array)
levels = st.integers(501, 999).map(lambda value: D(value) / 1000)


@given(returns_lists, levels)
def test_expected_shortfall_is_at_least_var(returns, confidence):
    assert var.historical_es(returns, confidence) >= var.historical_var(returns, confidence) - 1e-12
    assert var.parametric_es(returns, confidence) >= var.parametric_var(returns, confidence)


@given(returns_lists, levels)
def test_var_is_exceeded_by_at_most_the_tail_share(returns, confidence):
    estimate = var.historical_var(returns, confidence)
    assert (-returns > estimate).sum() <= var.tail_size(len(returns), confidence)
    assert (-returns >= estimate).sum() >= var.tail_size(len(returns), confidence)


# LRatioPOF and PValuePOF printed in the MathWorks documentation of varbacktest/pof:
# https://www.mathworks.com/help/risk/varbacktest.pof.html (read on 2027-01-01)
@pytest.mark.parametrize(
    ("exceptions", "confidence", "statistic", "p_value"),
    [
        (57, "0.95", 0.46147, 0.49694),
        (59, "0.95", 0.91023, 0.34005),
        (17, "0.99", 3.5118, 0.060933),
        (12, "0.99", 0.22768, 0.63325),
        (22, "0.99", 9.8298, 0.0017171),
    ],
)
def test_kupiec_published_values(exceptions, confidence, statistic, p_value):
    result = var.kupiec(1043, exceptions, D(confidence))
    assert result.statistic == pytest.approx(statistic, rel=2e-5)
    assert result.p_value == pytest.approx(p_value, rel=2e-5)


def test_kupiec_without_exceptions():
    # -2 * 250 * ln(0.99) = 5.025168. Zero exceptions in 250 days is already too few at 5%.
    result = var.kupiec(250, 0, D("0.99"))
    assert result.statistic == pytest.approx(5.025168, abs=1e-6)
    assert result.rejected


def test_kupiec_with_exceptions_every_day():
    # -2 * 3 * ln(0.05) = 17.974394
    result = var.kupiec(3, 3, D("0.95"))
    assert result.statistic == pytest.approx(17.974394, abs=1e-6)
    assert result.rejected


def test_kupiec_exact_match_is_zero():
    result = var.kupiec(100, 5, D("0.95"))
    assert result.statistic == pytest.approx(0, abs=1e-9)
    assert result.p_value == pytest.approx(1, abs=1e-4)


def test_kupiec_refuses_impossible_counts():
    with pytest.raises(ValueError, match="exceptions"):
        var.kupiec(5, 6, D("0.95"))


def series(values):
    return table(x=list(values))["x"]


def test_backtest_by_hand():
    # Window 2 at 95%: VaR is the worst of the two returns before each day.
    # day 3: VaR 0.02, loss 0.03 -> exception. day 4: VaR 0.03, loss 0.03 -> equal, no exception.
    # day 5: VaR 0.03, loss 0.01 -> none.
    result = var.backtest(
        series([-0.02, -0.01, -0.03, -0.03, -0.01]), D("0.95"), Method.HISTORICAL, 2
    )
    assert result.estimates.tolist() == [0.02, 0.03, 0.03]
    assert result.exceptions == (result.returns.index[0],)
    assert result.days == 3
    assert result.test == var.kupiec(3, 1, D("0.95"))


@given(
    st.lists(st.floats(-0.3, 0.3), min_size=12, max_size=40),
    st.data(),
    st.sampled_from(Method),
)
def test_later_returns_do_not_change_an_estimate(values, data, method):
    window = 10
    day = data.draw(st.integers(window, len(values) - 1))
    changed = values[:day] + data.draw(
        st.lists(st.floats(-0.3, 0.3), min_size=len(values) - day, max_size=len(values) - day)
    )
    before = var.rolling_var(series(values), D("0.95"), method, window)
    after = var.rolling_var(series(changed), D("0.95"), method, window)
    # The estimate for `day` itself is included: its own return may change too.
    count = day - window + 1
    assert before.iloc[:count].tolist() == after.iloc[:count].tolist()


def test_later_prices_do_not_change_earlier_estimates():
    rng = np.random.default_rng(1)
    prices = table(
        A=list(100 * np.cumprod(1 + rng.normal(0, 0.01, 60))),
        B=list(50 * np.cumprod(1 + rng.normal(0, 0.02, 60))),
    )
    changed = prices.copy()
    changed.iloc[40:] *= 3.0

    def estimates(frame: pd.DataFrame) -> pd.Series:
        daily = portfolio_returns(build_history(frame).daily_returns, [0.7, -0.2])
        return var.rolling_var(daily, D("0.95"), Method.HISTORICAL, 20)

    day = prices.index[40]
    before, after = estimates(prices), estimates(changed)
    assert before[:day].tolist() == after[:day].tolist()
    assert before[day:].tolist() != after[day:].tolist()


def test_an_estimate_uses_the_return_of_the_day_before():
    values = [0.0] * 10 + [-0.25, 0.0]
    estimates = var.rolling_var(series(values), D("0.95"), Method.HISTORICAL, 10)
    assert estimates.tolist() == [0.0, 0.25]


def test_backtest_needs_more_than_the_window():
    with pytest.raises(RiskInputError, match="more than 3"):
        var.backtest(series([0.1, 0.2, 0.1]), D("0.95"), Method.HISTORICAL, 3)
