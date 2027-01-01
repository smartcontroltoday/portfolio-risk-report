"""Turns holdings, prices and settings into the numbers, warnings and stated conventions."""

import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal

import numpy as np
import pandas as pd

from risk import metrics, var
from risk.errors import RiskInputError
from risk.io import LONG_GAP_WEEKDAYS, Holdings, PriceHistory, Settings
from risk.metrics import Concentration, Drawdown
from risk.stress import StressResult, run_scenario
from risk.var import Backtest, Method

CENT = Decimal("0.01")
SHOWN_DATES = 8


@dataclass(frozen=True)
class Position:
    symbol: str
    quantity: Decimal
    price: Decimal
    value: Decimal
    weight: Decimal  # of net asset value, negative for a short
    share_of_gross: Decimal
    volatility: float
    beta: float | None


@dataclass(frozen=True)
class TailRisk:
    method: Method
    confidence: Decimal
    var: float
    es: float


@dataclass(frozen=True)
class RiskReport:
    currency: str
    benchmark: str
    valuation_date: dt.date
    first_date: dt.date
    positions: tuple[Position, ...]
    cash: Decimal
    nav: Decimal
    gross: Decimal
    net: Decimal
    complete_dates: int
    excluded_dates: tuple[dt.date, ...]
    returns: pd.Series
    path: pd.Series
    benchmark_path: pd.Series
    volatility: float
    benchmark_volatility: float
    total_return: float
    drawdown: Drawdown
    beta: float | None
    concentration: Concentration
    correlation_symbols: tuple[str, ...]
    correlations: tuple[tuple[float | None, ...], ...]
    tail: tuple[TailRisk, ...]
    stress: tuple[StressResult, ...]
    backtests: tuple[Backtest, ...]
    backtest_window: int
    missing_warnings: tuple[str, ...]  # missing prices; these change the exit code
    other_warnings: tuple[str, ...]
    conventions: tuple[tuple[str, str], ...]

    def money(self, fraction: float) -> Decimal:
        """A statistical estimate, as a fraction of net asset value, in the base currency."""
        return (Decimal(repr(fraction)) * self.nav).quantize(CENT)


def _list_dates(dates: Sequence[dt.date]) -> str:
    shown = ", ".join(str(day) for day in dates[:SHOWN_DATES])
    rest = len(dates) - SHOWN_DATES
    return f"{shown} and {rest} more up to {dates[-1]}" if rest > 0 else shown


def _missing_warnings(history: PriceHistory) -> tuple[str, ...]:
    if not history.missing:
        return ()
    excluded = len(history.excluded_dates)
    lost = len(history.table) - 1 - len(history.daily_returns)
    lines = [
        f"{excluded} of {len(history.table)} dates excluded for all symbols because of missing "
        f"prices. {lost} daily returns are not used. No price was filled in."
    ]
    for gap in history.missing:
        who = gap.symbol or f"All symbols ({LONG_GAP_WEEKDAYS} or more weekdays in a row)"
        lines.append(f"{who}: no price on {len(gap.dates)} date(s): {_list_dates(gap.dates)}")
    last = history.table.index[-1]
    valuation = history.prices.index[-1]
    if valuation != last:
        lines.append(
            f"The portfolio is valued on {valuation}, not on the latest date {last}, "
            "because prices are missing at the end."
        )
    return tuple(lines)


def _other_warnings(settings: Settings, returns: int, backtest: bool) -> tuple[str, ...]:
    lines = []
    for level in settings.confidences:
        if var.tail_size(returns, level) < 1:
            lines.append(
                f"{returns} returns are too few for {level:.1%} historical VaR: "
                "it is simply the worst observed loss."
            )
        if backtest and var.tail_size(settings.backtest_window, level) < 1:
            lines.append(
                f"The backtest window of {settings.backtest_window} returns is too short for "
                f"{level:.1%} historical VaR: each estimate is the worst loss in the window."
            )
    if not backtest:
        lines.append(
            f"No VaR backtest: it needs more than {settings.backtest_window} daily returns, "
            f"there are {returns}."
        )
    return tuple(lines)


def _conventions(
    settings: Settings, history: PriceHistory, nav: Decimal
) -> tuple[tuple[str, str], ...]:
    prices, returns = history.prices, history.daily_returns
    levels = " and ".join(f"{level:.1%}" for level in settings.confidences)
    currency = settings.base_currency
    return (
        (
            "Currency",
            f"Everything is in {currency}. Positions in another currency are refused, not "
            f"converted. The price file has no currency column, so its prices are taken as "
            f"{currency}.",
        ),
        (
            "Valuation",
            f"Signed quantity times the close of {prices.index[-1]}, the last date with prices "
            f"for every symbol. Values use decimal arithmetic. Net asset value (NAV) is the sum "
            f"of signed position values plus cash: {nav.quantize(CENT):,} {currency}.",
        ),
        (
            "Portfolio history",
            "Hypothetical: today's weights are applied to every past day, as if the portfolio "
            "were rebalanced daily without cost. This is not the track record of the account; "
            "past trades and holdings are not known to this tool.",
        ),
        (
            "Short positions",
            "Negative quantity, value and weight. A short gains when the price falls. Borrowing "
            "costs, dividends owed and margin calls are not modelled.",
        ),
        (
            "Cash",
            "Counts in the NAV with a return of zero. Proceeds of short sales must already be "
            "included in it. Negative cash is a loan, without interest.",
        ),
        (
            "Returns",
            "Simple daily returns, close to close: price / previous price - 1. Dividends are "
            "included only if the prices are adjusted for them. An unadjusted split looks like "
            "a real price move.",
        ),
        (
            "Dates used",
            f"{len(prices)} dates from {prices.index[0]} to {prices.index[-1]} and "
            f"{len(returns)} daily returns, the same sample for every statistic. A date with a "
            "missing price is excluded for all symbols, together with the return into it and "
            "the return out of it. Nothing is filled or interpolated.",
        ),
        (
            "Calendar",
            f"Session dates come from the bar time in {settings.timezone}. There is no exchange "
            f"calendar: {history.quiet_weekdays} weekday(s) without a price for any symbol are "
            f"treated as holidays. {LONG_GAP_WEEKDAYS} or more such weekdays in a row are "
            "reported as missing prices.",
        ),
        (
            "Volatility",
            f"Sample standard deviation (n - 1) of daily returns times the square root of "
            f"{metrics.TRADING_DAYS}.",
        ),
        (
            "Drawdown",
            "Largest fall of the hypothetical portfolio from its highest close, as a fraction "
            "of that close. The path also includes the price change across excluded dates, so "
            "a loss during a gap is not hidden.",
        ),
        (
            "VaR and ES",
            f"Horizon one trading day, confidence {levels}, as a fraction of NAV. Losses are "
            "positive numbers; a negative value would mean a gain.",
        ),
        (
            "Historical method",
            "All daily returns have equal weight. VaR is the k-th worst return, k = n x (1 - "
            "confidence) rounded up, without interpolation. ES is the average of the worst "
            "n x (1 - confidence) returns; a fractional return counts with its fraction.",
        ),
        (
            "Parametric method",
            "Normal distribution with the sample mean and the sample standard deviation (n - 1) "
            "of daily returns. Market returns usually have fatter tails than this.",
        ),
        (
            "Beta and correlation",
            f"Beta is the covariance with {settings.benchmark} divided by its variance. "
            "Correlation is Pearson's. Both use the daily returns above, with a risk-free rate "
            "of zero.",
        ),
        (
            "Concentration",
            "Shares of gross exposure (absolute position values, without cash). The Herfindahl "
            "index is the sum of squared shares; its inverse is the effective number of "
            "positions.",
        ),
        (
            "Stress scenarios",
            "Instant price moves on today's positions. No probability is attached to them. "
            "With a benchmark move, a price falls by 100% at most.",
        ),
        (
            "VaR backtest",
            f"Out of sample: the VaR for a day is estimated from the {settings.backtest_window} "
            "daily returns before it, and an exception is a loss larger than that VaR. It tests "
            "the method on the hypothetical portfolio, whose weights are today's. Kupiec's test "
            "checks the number of exceptions only, not whether they come in clusters.",
        ),
        (
            "Number format",
            "Statistics are estimates in binary floating point. Position values, NAV, exposure "
            "and stress results are decimal; betas and past price changes enter stress results "
            "rounded to six decimals.",
        ),
    )


def analyse(holdings: Holdings, history: PriceHistory, settings: Settings) -> RiskReport:
    """`history` must contain every held symbol and the benchmark."""
    if holdings.currency != settings.base_currency:
        raise RiskInputError("the holdings are not in the base currency")
    prices = history.prices
    returns = history.daily_returns
    if len(returns) < 2:
        raise RiskInputError(
            "fewer than two daily returns are left after excluding dates with missing prices"
        )
    symbols = list(holdings.quantities)
    valuation_date = prices.index[-1]
    # repr gives the shortest decimal that identifies the double, which is the quoted price.
    quotes = {s: Decimal(repr(float(prices[s].iloc[-1]))) for s in symbols}
    values = {s: quantity * quotes[s] for s, quantity in holdings.quantities.items()}
    net = sum(values.values(), Decimal(0))
    gross = sum((abs(value) for value in values.values()), Decimal(0))
    nav = net + holdings.cash
    if nav <= 0:
        raise RiskInputError(
            f"net asset value is {nav.quantize(CENT):,}; risk as a fraction of it is undefined"
        )

    benchmark = returns[settings.benchmark].to_numpy(dtype=np.float64)
    columns = {s: returns[s].to_numpy(dtype=np.float64) for s in symbols}
    betas = {s: metrics.beta(columns[s], benchmark) for s in symbols}
    weights = [float(values[s] / nav) for s in symbols]
    daily = metrics.portfolio_returns(returns[symbols], weights)
    daily_values = daily.to_numpy(dtype=np.float64)
    chained = history.chained_returns
    path = metrics.value_path(prices.index[0], metrics.portfolio_returns(chained[symbols], weights))

    together = [*symbols, *([] if settings.benchmark in symbols else [settings.benchmark])]
    matrix = tuple(
        tuple(
            metrics.correlation(
                returns[a].to_numpy(dtype=np.float64), returns[b].to_numpy(dtype=np.float64)
            )
            for b in together
        )
        for a in together
    )
    tail = []
    for level in settings.confidences:
        h, p = Method.HISTORICAL, Method.PARAMETRIC
        h_var, h_es = (
            var.historical_var(daily_values, level),
            var.historical_es(daily_values, level),
        )
        p_var, p_es = (
            var.parametric_var(daily_values, level),
            var.parametric_es(daily_values, level),
        )
        tail += [TailRisk(h, level, h_var, h_es), TailRisk(p, level, p_var, p_es)]

    enough = len(daily) > settings.backtest_window
    backtests = tuple(
        var.backtest(daily, level, method, settings.backtest_window)
        for level in settings.confidences
        for method in Method
        if enough
    )
    return RiskReport(
        currency=settings.base_currency,
        benchmark=settings.benchmark,
        valuation_date=valuation_date,
        first_date=prices.index[0],
        positions=tuple(
            Position(
                symbol=s,
                quantity=holdings.quantities[s],
                price=quotes[s],
                value=values[s],
                weight=values[s] / nav,
                share_of_gross=abs(values[s]) / gross,
                volatility=metrics.annualised_volatility(columns[s]),
                beta=betas[s],
            )
            for s in symbols
        ),
        cash=holdings.cash,
        nav=nav,
        gross=gross,
        net=net,
        complete_dates=len(prices),
        excluded_dates=history.excluded_dates,
        returns=daily,
        path=path,
        benchmark_path=metrics.value_path(prices.index[0], chained[settings.benchmark]),
        volatility=metrics.annualised_volatility(daily_values),
        benchmark_volatility=metrics.annualised_volatility(benchmark),
        total_return=float(path.iloc[-1]) - 1.0,
        drawdown=metrics.max_drawdown(path),
        beta=metrics.beta(daily_values, benchmark),
        concentration=metrics.concentration([float(value) for value in values.values()]),
        correlation_symbols=tuple(together),
        correlations=matrix,
        tail=tuple(tail),
        stress=tuple(
            run_scenario(scenario, values, nav, betas, prices) for scenario in settings.scenarios
        ),
        backtests=backtests,
        backtest_window=settings.backtest_window,
        missing_warnings=_missing_warnings(history),
        other_warnings=_other_warnings(settings, len(daily), enough),
        conventions=_conventions(settings, history, nav),
    )
