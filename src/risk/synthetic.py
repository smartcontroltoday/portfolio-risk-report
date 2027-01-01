"""Generator of the example portfolio. Every ticker and every price is invented.

Daily returns follow a one-factor model: r = drift + beta * market + own noise. The market noise
has Student-t tails with 5 degrees of freedom. In sessions 380 to 439 the noise of the market
and of the assets is three times larger and the market drifts down. Then two gaps are cut out of
the prices. A fixed seed makes the files reproducible. Sessions are all weekdays: this invented
market has no holidays.
"""

import datetime as dt
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from risk.io import BARS_COLUMNS
from risk.metrics import Floats

SEED = 20270101
FIRST_SESSION = dt.date(2023, 1, 2)
SESSIONS = 780
VOLATILE = slice(380, 440)
ZONE = ZoneInfo("America/New_York")


@dataclass(frozen=True)
class Asset:
    symbol: str
    start_price: float
    beta: float
    own_noise: float  # daily standard deviation
    drift: float


ASSETS = (
    Asset("ALFA-X", 84.0, 1.25, 0.0110, 0.0004),
    Asset("BRVO-X", 142.0, 0.70, 0.0070, 0.0002),
    Asset("CRGO-X", 31.0, 1.05, 0.0150, 0.0001),
    Asset("DLTA-X", 67.0, 1.40, 0.0140, 0.0000),
    Asset("ECHO-X", 52.0, 0.25, 0.0060, 0.0001),
    Asset("BENCH-X", 400.0, 1.00, 0.0000, 0.0000),
)
# Session numbers without a bar: three calm ones in a row, and one in the volatile period.
GAPS = {"CRGO-X": (150, 151, 152), "ECHO-X": (401,)}

POSITIONS = """\
symbol,quantity,currency
ALFA-X,1200,USD
BRVO-X,700,USD
CRGO-X,2500,USD
DLTA-X,-600,USD
ECHO-X,1500.5,USD
CASH,60000.00,USD
"""

SETTINGS = """\
# Settings of the example report. All tickers are fictional.
base_currency = "USD"
benchmark = "BENCH-X"
timezone = "America/New_York"   # of the exchange; gives the session date of each bar
confidences = [0.95, 0.99]
backtest_window = 250           # returns used for each VaR estimate

# A scenario has exactly one kind of input. Shocks are fractions: -0.20 is a fall of 20%.
[[scenario]]
name = "Benchmark falls 20%"
benchmark = -0.20

[[scenario]]
name = "CRGO-X collapses"
default = -0.05
shocks = { "CRGO-X" = -0.60 }

[[scenario]]
name = "Short squeeze in DLTA-X"
default = 0.0
shocks = { "DLTA-X" = 0.50 }

[[scenario]]
name = "Repeat of the fall in summer 2024"
from = 2024-07-09
to = 2024-09-26
"""


def weekdays(first: dt.date, count: int) -> list[dt.date]:
    return [day.date() for day in pd.bdate_range(first, periods=count)]


def generate_bars(seed: int = SEED) -> pd.DataFrame:
    """Bars in the contract format, sorted by symbol and ts, without the rows in GAPS."""
    rng = np.random.default_rng(seed)
    scale = np.ones(SESSIONS)
    scale[VOLATILE] = 3.0
    # A t variable with 5 degrees of freedom has the variance 5/3.
    market: Floats = 0.008 * scale * rng.standard_t(5, SESSIONS) / np.sqrt(5 / 3) + 0.0004
    market[VOLATILE] -= 0.004
    days = weekdays(FIRST_SESSION, SESSIONS)
    stamps = [
        dt.datetime(day.year, day.month, day.day, tzinfo=ZONE).astimezone(dt.UTC) for day in days
    ]
    frames = []
    for asset in sorted(ASSETS, key=lambda item: item.symbol):
        noise = asset.own_noise * scale * rng.standard_normal(SESSIONS)
        returns = asset.drift + asset.beta * market + noise
        close = np.round(asset.start_price * np.cumprod(1.0 + returns), 2)
        opening = np.concatenate([[asset.start_price], close[:-1]])
        wick = 1.0 + 0.004 * scale * rng.random((2, SESSIONS))
        frame = pd.DataFrame(
            {
                "ts": stamps,
                "symbol": asset.symbol,
                "open": opening,
                "high": np.round(np.maximum(opening, close) * wick[0], 2),
                "low": np.round(np.minimum(opening, close) / wick[1], 2),
                "close": close,
                "volume": rng.integers(100_000, 900_000, SESSIONS),
            },
            columns=list(BARS_COLUMNS),
        )
        frames.append(frame.drop(index=list(GAPS.get(asset.symbol, ()))))
    return pd.concat(frames, ignore_index=True)


@dataclass(frozen=True)
class ExampleFiles:
    positions: Path
    prices: Path
    settings: Path


def write_example(directory: Path) -> ExampleFiles:
    directory.mkdir(parents=True, exist_ok=True)
    files = ExampleFiles(
        directory / "positions.csv", directory / "prices.csv", directory / "settings.toml"
    )
    files.positions.write_text(POSITIONS, encoding="utf-8", newline="\n")
    files.settings.write_text(SETTINGS, encoding="utf-8", newline="\n")
    bars = generate_bars()
    bars["ts"] = bars["ts"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    bars.to_csv(files.prices, index=False, lineterminator="\n")
    return files
