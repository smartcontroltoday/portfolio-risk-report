"""Reading positions, prices and settings.

Quantities, cash and position values are Decimal. The price table used for statistics is float64.
Nothing in this module fills, interpolates or carries a price forward.
"""

import csv
import datetime as dt
import re
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import pandas as pd

from risk.errors import RiskInputError
from risk.stress import Scenario

BARS_COLUMNS = ("ts", "symbol", "open", "high", "low", "close", "volume")
POSITION_COLUMNS = ("symbol", "quantity", "currency")
CASH = "CASH"
SYMBOL_PATTERN = re.compile(r"[A-Z0-9._-]+")
UTC_OFFSET = r"(?:Z|[+-]\d{2}:?\d{2})$"
# This many weekdays in a row without any price is treated as missing data, not as holidays.
LONG_GAP_WEEKDAYS = 3


@dataclass(frozen=True)
class Holdings:
    """Signed quantities (negative is short) and cash, all in one currency."""

    quantities: Mapping[str, Decimal]
    cash: Decimal
    currency: str


@dataclass(frozen=True)
class Settings:
    base_currency: str
    benchmark: str
    timezone: str = "America/New_York"
    confidences: tuple[Decimal, ...] = (Decimal("0.95"), Decimal("0.99"))
    backtest_window: int = 250
    scenarios: tuple[Scenario, ...] = ()


@dataclass(frozen=True)
class MissingPrices:
    """Dates on which `symbol` has no price. `symbol` is None if no symbol has one."""

    symbol: str | None
    dates: tuple[dt.date, ...]


@dataclass(frozen=True)
class PriceHistory:
    """Closing prices for the symbols in use.

    `table` has one row per session and keeps NaN where a price is missing. All statistics use the
    two derived tables, which contain complete rows only.
    """

    table: pd.DataFrame
    missing: tuple[MissingPrices, ...]
    quiet_weekdays: int  # weekdays without any price, short enough to be holidays

    @property
    def complete(self) -> pd.Series:
        return self.table.notna().all(axis=1)

    @property
    def prices(self) -> pd.DataFrame:
        """Rows in which every symbol has a price."""
        return self.table[self.complete]

    @property
    def excluded_dates(self) -> tuple[dt.date, ...]:
        return tuple(self.table.index[~self.complete])

    @property
    def daily_returns(self) -> pd.DataFrame:
        """Simple returns between neighbouring sessions that are both complete.

        One missing date therefore removes two returns: the one into it and the one out of it.
        """
        complete = self.complete
        returns = self.table / self.table.shift(1) - 1.0
        return returns[complete & complete.shift(1, fill_value=False)]

    @property
    def chained_returns(self) -> pd.DataFrame:
        """Simple returns between consecutive complete dates, also across excluded dates.

        Used only for the value path (drawdown, total return), so that a move that happened
        during a gap is not lost.
        """
        prices = self.prices
        return (prices / prices.shift(1) - 1.0).iloc[1:]


def parse_decimal(text: object, what: str) -> Decimal:
    try:
        value = Decimal(str(text).strip())
    except InvalidOperation:
        raise RiskInputError(f"{what}: {text!r} is not a number") from None
    if not value.is_finite():
        raise RiskInputError(f"{what}: {text!r} is not a finite number")
    return value


def load_positions(path: Path, base_currency: str) -> Holdings:
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if tuple(reader.fieldnames or ()) != POSITION_COLUMNS:
            raise RiskInputError(
                f"{path.name}: expected the columns {','.join(POSITION_COLUMNS)}, "
                f"found {','.join(reader.fieldnames or ())}"
            )
        rows = list(reader)

    quantities: dict[str, Decimal] = {}
    cash: Decimal | None = None
    foreign: dict[str, str] = {}
    for line, row in enumerate(rows, start=2):
        where = f"{path.name} line {line}"
        if None in row or None in row.values():
            raise RiskInputError(f"{where}: expected {len(POSITION_COLUMNS)} values")
        symbol, currency = row["symbol"].strip(), row["currency"].strip()
        quantity = parse_decimal(row["quantity"], f"{where}, quantity")
        if not SYMBOL_PATTERN.fullmatch(symbol):
            raise RiskInputError(f"{where}: invalid symbol {symbol!r}")
        if currency != base_currency:
            foreign[symbol] = currency or "(empty)"
        if symbol in quantities or (symbol == CASH and cash is not None):
            raise RiskInputError(f"{where}: {symbol} appears twice")
        if symbol == CASH:
            cash = quantity
        elif quantity == 0:
            raise RiskInputError(f"{where}: the quantity of {symbol} is zero")
        else:
            quantities[symbol] = quantity
    if foreign:
        listed = ", ".join(f"{symbol} ({currency})" for symbol, currency in foreign.items())
        raise RiskInputError(
            f"{path.name}: every row must be in the base currency {base_currency}; "
            f"not in it: {listed}. Currencies are not converted."
        )
    if not quantities:
        raise RiskInputError(f"{path.name}: no positions other than cash")
    return Holdings(quantities, cash if cash is not None else Decimal(0), base_currency)


def _read_bars(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        frame = pd.read_parquet(path)
    elif path.suffix == ".csv":
        # Symbols can consist of digits, and "NA" is a valid ticker.
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    else:
        raise RiskInputError(f"{path.name}: prices must be a .csv or .parquet file")
    absent = [column for column in BARS_COLUMNS if column not in frame.columns]
    if absent:
        raise RiskInputError(f"{path.name}: missing columns: {', '.join(absent)}")
    if path.suffix == ".csv":
        if not frame["ts"].str.contains(UTC_OFFSET, regex=True).all():
            raise RiskInputError(f"{path.name}: ts must carry a UTC offset, such as Z")
        try:
            frame["ts"] = pd.to_datetime(frame["ts"], utc=True, format="ISO8601")
            # An empty close is a missing price. It becomes NaN and is reported later.
            frame["close"] = frame["close"].replace("", "nan").astype("float64")
        except ValueError as error:
            raise RiskInputError(f"{path.name}: {error}") from None
    elif not isinstance(frame["ts"].dtype, pd.DatetimeTZDtype):
        raise RiskInputError(f"{path.name}: ts must be a timezone-aware timestamp")
    return frame


def load_prices(path: Path, symbols: Sequence[str], timezone: str) -> PriceHistory:
    """Read closes of `symbols` from a daily file in the Bars format.

    `ts` of a daily bar is midnight of the session date in the exchange timezone, converted to
    UTC. The session date is recovered with `timezone`.
    """
    try:
        zone = ZoneInfo(timezone)
    except (ZoneInfoNotFoundError, ValueError):
        raise RiskInputError(f"unknown timezone {timezone!r}") from None
    frame = _read_bars(path)
    frame = frame[frame["symbol"].isin(list(symbols))]
    unknown = [symbol for symbol in symbols if symbol not in set(frame["symbol"])]
    if unknown:
        raise RiskInputError(f"{path.name}: no prices at all for {', '.join(unknown)}")

    local = frame["ts"].dt.tz_convert(zone)
    off_midnight = local != local.dt.normalize()
    if off_midnight.any():
        raise RiskInputError(
            f"{path.name}: ts {frame['ts'][off_midnight].iloc[0]} is not midnight in {timezone}. "
            "Daily bars are required; check the timezone setting."
        )
    frame = pd.DataFrame(
        {"date": local.dt.date, "symbol": frame["symbol"], "close": frame["close"]}
    )
    duplicated = frame[frame.duplicated(["date", "symbol"])]
    if not duplicated.empty:
        first = duplicated.iloc[0]
        raise RiskInputError(f"{path.name}: {first['symbol']} has two bars on {first['date']}")
    invalid = frame[(frame["close"] <= 0) | np.isinf(frame["close"])]
    if not invalid.empty:
        first = invalid.iloc[0]
        raise RiskInputError(
            f"{path.name}: {first['symbol']} has the price {first['close']} on {first['date']}"
        )
    table = frame.pivot(index="date", columns="symbol", values="close").sort_index()
    return build_history(table[list(symbols)])


def build_history(table: pd.DataFrame) -> PriceHistory:
    """Find missing prices in a table of closes (index: session dates, columns: symbols).

    The sessions are all dates on which at least one symbol in use has a row. Weekdays without
    any row can be holidays; a run of LONG_GAP_WEEKDAYS or more is reported as missing data.
    """
    dates = set(table.index)
    weekdays = [day.date() for day in pd.bdate_range(table.index[0], table.index[-1])]
    long_gap: list[dt.date] = []
    quiet = 0
    run: list[dt.date] = []
    for day in weekdays:
        if day not in dates:
            run.append(day)
            continue
        if len(run) >= LONG_GAP_WEEKDAYS:
            long_gap += run
        else:
            quiet += len(run)
        run = []

    missing = []
    if long_gap:
        missing.append(MissingPrices(None, tuple(long_gap)))
    for symbol in table.columns:
        gaps = table.index[table[symbol].isna()]
        if len(gaps):
            missing.append(MissingPrices(str(symbol), tuple(gaps)))
    if long_gap:
        table = table.reindex(sorted(dates | set(long_gap)))
    return PriceHistory(table.astype("float64"), tuple(missing), quiet)


def _take(raw: dict[str, Any], key: str, kind: type, where: str) -> Any:  # noqa: ANN401
    if key not in raw:
        raise RiskInputError(f"{where}: {key} is missing")
    value = raw.pop(key)
    if not isinstance(value, kind) or isinstance(value, bool):
        raise RiskInputError(f"{where}: {key} has the wrong type")
    return value


def _number(value: object, where: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, int | str | Decimal):
        raise RiskInputError(f"{where}: expected a number")
    return parse_decimal(value, where)


def _no_rest(raw: dict[str, Any], where: str) -> None:
    if raw:
        raise RiskInputError(f"{where}: unknown settings: {', '.join(sorted(raw))}")


def _parse_scenario(raw: dict[str, Any], number: int) -> Scenario:
    name = _take(raw, "name", str, f"scenario {number}")
    where = f"scenario {name!r}"
    shocks = None
    if "shocks" in raw:
        shocks = {
            symbol: _number(value, f"{where}, {symbol}")
            for symbol, value in _take(raw, "shocks", dict, where).items()
        }
    default = _number(raw.pop("default"), where) if "default" in raw else None
    benchmark = _number(raw.pop("benchmark"), where) if "benchmark" in raw else None
    period = None
    if "from" in raw or "to" in raw:
        start, end = _take(raw, "from", dt.date, where), _take(raw, "to", dt.date, where)
        if isinstance(start, dt.datetime) or isinstance(end, dt.datetime):
            raise RiskInputError(f"{where}: from and to must be dates without a time")
        period = (start, end)
    _no_rest(raw, where)
    return Scenario(name, shocks=shocks, default=default, benchmark=benchmark, period=period)


def load_settings(path: Path) -> Settings:
    """Read the TOML settings. Unknown keys are refused, so a typo cannot be ignored."""
    try:
        # parse_float keeps 0.95 exact. The VaR tail size depends on it.
        raw = tomllib.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
        raise RiskInputError(f"{path.name}: {error}") from None
    where = path.name
    base_currency = _take(raw, "base_currency", str, where)
    benchmark = _take(raw, "benchmark", str, where)
    defaults = Settings(base_currency, benchmark)
    timezone = _take(raw, "timezone", str, where) if "timezone" in raw else defaults.timezone
    window = (
        _take(raw, "backtest_window", int, where)
        if "backtest_window" in raw
        else defaults.backtest_window
    )
    if window < 2:
        raise RiskInputError(f"{where}: backtest_window must be at least 2")
    confidences = defaults.confidences
    if "confidences" in raw:
        confidences = tuple(
            _number(value, f"{where}, confidences")
            for value in _take(raw, "confidences", list, where)
        )
    if not confidences or len(set(confidences)) != len(confidences):
        raise RiskInputError(f"{where}: confidences must be a list of different levels")
    if any(not Decimal("0.5") < level < 1 for level in confidences):
        raise RiskInputError(f"{where}: each confidence must be between 0.5 and 1")
    tables = _take(raw, "scenario", list, where) if "scenario" in raw else []
    if not all(isinstance(table, dict) for table in tables):
        raise RiskInputError(f"{where}: write each scenario as [[scenario]]")
    scenarios = tuple(_parse_scenario(table, i) for i, table in enumerate(tables, start=1))
    _no_rest(raw, where)
    return Settings(
        base_currency, benchmark, timezone, tuple(sorted(confidences)), window, scenarios
    )
