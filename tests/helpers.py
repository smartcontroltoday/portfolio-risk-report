import datetime as dt
from decimal import Decimal
from pathlib import Path

import pandas as pd

from risk.io import Holdings, PriceHistory, Settings, build_history
from risk.synthetic import ExampleFiles, write_example

D = Decimal
NAN = float("nan")


def table(start: dt.date = dt.date(2024, 1, 1), **prices: list[float]) -> pd.DataFrame:
    """Closes on consecutive weekdays. 2024-01-01 is a Monday."""
    length = len(next(iter(prices.values())))
    days = [day.date() for day in pd.bdate_range(start, periods=length)]
    return pd.DataFrame(prices, index=days)


# The fixture that the expected values in the tests are worked out for by hand.
# Returns: A +10%, -10%, +10%. B 0%, +10%, -10%.
# Values: A 10 * 108.9 = 1089, B -4 * 49.5 = -198, cash 109, so NAV = 1000.
# Weights: A 1.089, B -0.198. Portfolio returns: +0.1089, -0.1287, +0.1287.
def hand_history() -> PriceHistory:
    return build_history(table(A=[100.0, 110.0, 99.0, 108.9], B=[50.0, 50.0, 55.0, 49.5]))


HAND_HOLDINGS = Holdings({"A": D(10), "B": D(-4)}, D(109), "USD")
HAND_SETTINGS = Settings("USD", "A")


def example(tmp_path: Path) -> ExampleFiles:
    return write_example(tmp_path / "input")


def report_args(files: ExampleFiles, out: Path) -> list[str]:
    return [
        "report",
        f"--positions={files.positions}",
        f"--prices={files.prices}",
        f"--settings={files.settings}",
        f"--out={out}",
    ]
