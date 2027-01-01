"""Stress scenarios: an instant price move applied to today's position values.

The profit or loss is computed in Decimal. Shocks are fractions: -0.20 is a fall of 20%.
"""

import datetime as dt
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal

import numpy as np
import pandas as pd

from risk.errors import RiskInputError

TOTAL_LOSS = Decimal(-1)
SHOCK_STEP = Decimal("0.000001")


@dataclass(frozen=True)
class Scenario:
    """Exactly one kind: explicit shocks, a benchmark move through beta, or a past period."""

    name: str
    shocks: Mapping[str, Decimal] | None = None
    default: Decimal | None = None  # for symbols not listed in `shocks`
    benchmark: Decimal | None = None
    period: tuple[dt.date, dt.date] | None = None

    def __post_init__(self) -> None:
        explicit = self.shocks is not None or self.default is not None
        if sum((explicit, self.benchmark is not None, self.period is not None)) != 1:
            raise RiskInputError(
                f"scenario {self.name!r}: set exactly one of shocks/default, benchmark, from/to"
            )
        given = [*(self.shocks or {}).values(), self.default, self.benchmark]
        if any(shock is not None and shock < TOTAL_LOSS for shock in given):
            raise RiskInputError(f"scenario {self.name!r}: a price cannot fall by more than 100%")
        if self.period and self.period[0] >= self.period[1]:
            raise RiskInputError(f"scenario {self.name!r}: from must be before to")


@dataclass(frozen=True)
class StressResult:
    name: str
    description: str
    shocks: Mapping[str, Decimal]
    pnl_by_symbol: Mapping[str, Decimal]
    pnl: Decimal
    pnl_fraction: Decimal  # of net asset value


def _as_shock(value: float) -> Decimal:
    return Decimal(repr(float(value))).quantize(SHOCK_STEP)


def resolve_shocks(
    scenario: Scenario,
    symbols: list[str],
    betas: Mapping[str, float | None],
    prices: pd.DataFrame,
) -> tuple[dict[str, Decimal], str]:
    """The price move of every position, and a sentence that says where it comes from."""
    where = f"scenario {scenario.name!r}"
    if scenario.benchmark is not None:
        shocks = {}
        for symbol in symbols:
            beta = betas[symbol]
            if beta is None:
                raise RiskInputError(f"{where}: {symbol} has no beta, the benchmark never moved")
            # A linear beta can ask for a fall of more than 100%. A price stops at zero.
            shocks[symbol] = max(_as_shock(beta) * scenario.benchmark, TOTAL_LOSS)
        return shocks, f"Benchmark {scenario.benchmark:+.1%}, each position moves by its beta"
    if scenario.period is not None:
        for day in scenario.period:
            if day not in prices.index:
                raise RiskInputError(f"{where}: {day} is not a date with prices for every symbol")
        first, last = prices[symbols].loc[list(scenario.period)].to_numpy(dtype=np.float64)
        moves = dict(zip(symbols, last / first - 1.0, strict=True))
        text = f"Price changes from {scenario.period[0]} to {scenario.period[1]}, close to close"
        return {symbol: _as_shock(move) for symbol, move in moves.items()}, text

    given = dict(scenario.shocks or {})
    unknown = sorted(set(given) - set(symbols))
    if unknown:
        raise RiskInputError(f"{where}: not in the portfolio: {', '.join(unknown)}")
    shocks = {}
    for symbol in symbols:
        shock = given.get(symbol, scenario.default)
        if shock is None:
            raise RiskInputError(f"{where}: no shock for {symbol} and no default")
        shocks[symbol] = shock
    parts = [f"{symbol} {shock:+.1%}" for symbol, shock in given.items()]
    if scenario.default is not None and len(given) < len(symbols):
        parts.append(f"{'others' if given else 'all positions'} {scenario.default:+.1%}")
    return shocks, ", ".join(parts)


def run_scenario(
    scenario: Scenario,
    values: Mapping[str, Decimal],
    nav: Decimal,
    betas: Mapping[str, float | None],
    prices: pd.DataFrame,
) -> StressResult:
    shocks, description = resolve_shocks(scenario, list(values), betas, prices)
    pnl_by_symbol = {symbol: value * shocks[symbol] for symbol, value in values.items()}
    pnl = sum(pnl_by_symbol.values(), Decimal(0))
    return StressResult(scenario.name, description, shocks, pnl_by_symbol, pnl, pnl / nav)
