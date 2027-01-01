import datetime as dt

import pytest

from risk.errors import RiskInputError
from risk.stress import Scenario, run_scenario

from helpers import D, table

VALUES = {"A": D(1089), "B": D(-198)}
NAV = D(1000)
BETAS = {"A": 1.0, "B": -0.75}
PRICES = table(A=[100.0, 110.0, 99.0], B=[50.0, 50.0, 55.0])


def run(scenario, betas=BETAS):
    return run_scenario(scenario, VALUES, NAV, betas, PRICES)


def test_explicit_shocks_by_hand():
    result = run(Scenario("x", shocks={"B": D("0.5")}, default=D("-0.1")))
    # A: 1089 * -0.1. The short loses when the price rises: -198 * 0.5.
    assert result.pnl_by_symbol == {"A": D("-108.9"), "B": D("-99.0")}
    assert result.pnl == D("-207.9")
    assert result.pnl_fraction == D("-0.2079")


def test_benchmark_shock_by_hand():
    result = run(Scenario("x", benchmark=D("-0.2")))
    # A: 1089 * -0.2. B: shock -0.75 * -0.2 = +0.15, on -198.
    assert result.pnl == D("-217.8") + D("-29.7")


def test_benchmark_shock_stops_at_a_total_loss():
    result = run(Scenario("x", benchmark=D("-0.5")), {"A": 3.0, "B": 1.0})
    assert result.shocks["A"] == -1


def test_past_period_by_hand():
    result = run(Scenario("x", period=(dt.date(2024, 1, 1), dt.date(2024, 1, 3))))
    assert result.shocks == {"A": D("-0.01"), "B": D("0.1")}
    assert result.pnl == D("-10.89") + D("-19.8")


@pytest.mark.parametrize(
    ("scenario", "message"),
    [
        (Scenario("x", shocks={"A": D(0)}), "no shock for B"),
        (Scenario("x", shocks={"AA": D(0)}, default=D(0)), "not in the portfolio: AA"),
        (Scenario("x", period=(dt.date(2024, 1, 1), dt.date(2024, 1, 6))), "2024-01-06 is not"),
    ],
)
def test_incomplete_scenarios_are_refused(scenario, message):
    with pytest.raises(RiskInputError, match=message):
        run(scenario)


def test_benchmark_shock_needs_a_beta():
    with pytest.raises(RiskInputError, match="no beta"):
        run(Scenario("x", benchmark=D("-0.2")), {"A": None, "B": 1.0})
