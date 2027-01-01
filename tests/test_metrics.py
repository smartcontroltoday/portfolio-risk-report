import dataclasses
import datetime as dt
import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from risk import metrics
from risk.analysis import analyse
from risk.errors import RiskInputError
from risk.io import Holdings, build_history

from helpers import HAND_HOLDINGS, HAND_SETTINGS, NAN, D, hand_history, table


@pytest.fixture(scope="module")
def report():
    return analyse(HAND_HOLDINGS, hand_history(), HAND_SETTINGS)


def test_values_and_exposure_by_hand(report):
    a, b = report.positions
    assert (a.value, b.value) == (D("1089.0"), D("-198.0"))
    assert (report.nav, report.gross, report.net) == (1000, 1287, 891)
    assert (a.weight, b.weight) == (D("1.089"), D("-0.198"))
    assert isinstance(report.nav, D)


def test_position_value_has_no_binary_rounding():
    history = build_history(table(A=[0.1, 0.2, 0.1], B=[1.0, 1.1, 1.0]))
    report = analyse(Holdings({"A": D(3)}, D("0.1"), "USD"), history, HAND_SETTINGS)
    assert report.positions[0].value == D("0.3")
    assert report.nav == D("0.4")


def test_portfolio_returns_by_hand(report):
    assert report.returns.tolist() == pytest.approx([0.1089, -0.1287, 0.1287])


def test_volatility_by_hand(report):
    # Deviations of A from its mean 1/30: 2/30, -4/30, 2/30. Sum of squares 24/900, n - 1 = 2.
    assert report.positions[0].volatility == pytest.approx(math.sqrt(24 / 900 / 2 * 252))


def test_beta_and_correlation_by_hand(report):
    # Cross products of B and A: 0 - 4/300 - 2/300 = -0.02. Divided by 24/900 gives -0.75.
    assert [p.beta for p in report.positions] == pytest.approx([1.0, -0.75])
    # 1.089 * 1 + (-0.198) * (-0.75)
    assert report.beta == pytest.approx(1.2375)
    # -0.02 / sqrt(24/900 * 0.02) = -sqrt(3) / 2
    assert report.correlations[0][1] == pytest.approx(-math.sqrt(3) / 2)
    assert report.correlation_symbols == ("A", "B")


def test_drawdown_by_hand(report):
    # Path 1, 1.1089, 0.96618457, 1.090532...: below the peak again at the end.
    assert report.path.iloc[2] == pytest.approx(1.1089 * 0.8713)
    assert report.drawdown.depth == pytest.approx(0.1287)
    assert (report.drawdown.peak, report.drawdown.trough) == (
        dt.date(2024, 1, 2),
        dt.date(2024, 1, 3),
    )
    assert report.drawdown.recovered is None


def test_drawdown_recovery_and_loss_from_the_first_day():
    path = table(x=[1.0, 0.5, 0.8, 1.0, 1.2, 0.9])["x"]
    result = metrics.max_drawdown(path)
    assert result.depth == 0.5
    assert (result.peak, result.trough, result.recovered) == (
        path.index[0],
        path.index[1],
        path.index[3],
    )


def test_concentration_by_hand(report):
    shares = 1089 / 1287, 198 / 1287
    assert report.concentration.largest == pytest.approx(shares[0])
    assert report.concentration.top_three == pytest.approx(1.0)
    assert report.concentration.herfindahl == pytest.approx(shares[0] ** 2 + shares[1] ** 2)


def test_equal_positions_give_their_count():
    assert metrics.concentration([5, -5, 5, 5]).effective_positions == pytest.approx(4)


def test_constant_series_has_no_beta_or_correlation():
    flat, moving = np.full(3, 0.001), np.array([0.1, -0.1, 0.2])
    assert metrics.beta(moving, flat) is None
    assert metrics.correlation(moving, flat) is None
    assert metrics.beta(flat, moving) == pytest.approx(0)


def test_short_position_gains_when_the_price_falls():
    history = build_history(table(A=[100.0, 90.0, 99.0], B=[1.0, 1.1, 1.0]))
    report = analyse(Holdings({"A": D(-1)}, D(198), "USD"), history, HAND_SETTINGS)
    assert report.positions[0].weight == -1
    assert report.returns.iloc[0] == pytest.approx(0.1)


def test_cash_dampens_the_portfolio():
    def with_cash(cash):
        return analyse(
            dataclasses.replace(HAND_HOLDINGS, cash=D(cash)), hand_history(), HAND_SETTINGS
        )

    # NAV 891 + 109 = 1000 against 891 + 1109 = 2000.
    assert with_cash(1109).volatility == pytest.approx(with_cash(109).volatility / 2)


@pytest.mark.parametrize("cash", ["-891", "-2000"])
def test_nav_must_be_positive(cash):
    holdings = dataclasses.replace(HAND_HOLDINGS, cash=D(cash))
    with pytest.raises(RiskInputError, match="net asset value"):
        analyse(holdings, hand_history(), HAND_SETTINGS)


def test_ruin_in_the_past_is_refused():
    with pytest.raises(RiskInputError, match="loses its whole value"):
        metrics.value_path(dt.date(2024, 1, 1), table(x=[0.1, -1.2])["x"])


@given(st.lists(st.floats(-0.5, 0.5), min_size=1, max_size=40))
def test_drawdown_matches_a_direct_search(returns):
    path = metrics.value_path(dt.date(2023, 12, 29), table(x=returns)["x"])
    values = path.tolist()
    direct = max(1 - later / values[i] for i in range(len(values)) for later in values[i:])
    assert metrics.max_drawdown(path).depth == pytest.approx(direct, abs=1e-12)


def test_a_loss_during_a_gap_shows_in_the_drawdown_but_not_in_the_daily_returns():
    history = build_history(table(A=[100.0, 110.0, 50.0, 55.0, 54.0], B=[1.0, 1.0, NAN, 1.0, 1.0]))
    report = analyse(Holdings({"A": D(1), "B": D(1)}, D(0), "USD"), history, HAND_SETTINGS)
    # A falls from 110 to 55 while the price of B is missing; then from 55 to 54.
    weight = 54 / 55
    lowest = (1 - 0.5 * weight) * (1 - weight / 55)
    assert report.drawdown.depth == pytest.approx(1 - lowest)
    assert report.returns.min() == pytest.approx(-weight / 55)
