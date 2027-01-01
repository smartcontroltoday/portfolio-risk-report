import datetime as dt

import numpy as np
import pandas as pd
import pytest

from risk.errors import RiskInputError
from risk.io import build_history, load_positions, load_prices, load_settings

from helpers import NAN, D, example, table

ZONE = "America/New_York"
HEADER = "ts,symbol,open,high,low,close,volume\n"


def bar(ts, symbol, close):
    return f"{ts},{symbol},{close},{close},{close},{close},1\n"


def prices_file(tmp_path, *bars):
    path = tmp_path / "prices.csv"
    path.write_text(HEADER + "".join(bar(*values) for values in bars))
    return path


def positions_file(tmp_path, text):
    path = tmp_path / "positions.csv"
    path.write_text("symbol,quantity,currency\n" + text)
    return path


def test_positions(tmp_path):
    path = positions_file(tmp_path, "AAA,1.5,USD\nBBB,-20,USD\nCASH,-3.10,USD\n")
    holdings = load_positions(path, "USD")
    assert holdings.quantities == {"AAA": D("1.5"), "BBB": D(-20)}
    assert holdings.cash == D("-3.10")


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("AAA,1,USD\nBBB,2,EUR\nCASH,5,GBP\n", r"BBB \(EUR\), CASH \(GBP\).*not converted"),
        ("AAA,1,\n", "base currency USD"),
        ("AAA,1,USD\nAAA,2,USD\n", "twice"),
        ("CASH,1,USD\nCASH,2,USD\nAAA,1,USD\n", "twice"),
        ("AAA,0,USD\n", "zero"),
        ("AAA,nan,USD\n", "finite"),
        ("AAA,ten,USD\n", "not a number"),
        ("AAA,1\n", "expected 3 values"),
        ("CASH,1,USD\n", "no positions"),
        ("a b,1,USD\n", "invalid symbol"),
    ],
)
def test_bad_positions_are_refused(tmp_path, text, message):
    with pytest.raises(RiskInputError, match=message):
        load_positions(positions_file(tmp_path, text), "USD")


def test_session_date_follows_the_exchange_timezone(tmp_path):
    # Midnight in New York is 05:00Z in winter and 04:00Z in summer.
    path = prices_file(
        tmp_path, ("2024-03-08T05:00:00Z", "A", 1), ("2024-03-11T04:00:00+00:00", "A", 2)
    )
    history = load_prices(path, ["A"], ZONE)
    assert list(history.table.index) == [dt.date(2024, 3, 8), dt.date(2024, 3, 11)]


def test_date_east_of_utc(tmp_path):
    # Midnight of 9 January in Tokyo is 15:00Z on 8 January.
    path = prices_file(tmp_path, ("2024-01-08T15:00:00Z", "A", 1))
    assert list(load_prices(path, ["A"], "Asia/Tokyo").table.index) == [dt.date(2024, 1, 9)]


@pytest.mark.parametrize(
    ("bars", "message"),
    [
        ([("2024-01-02T14:30:00Z", "A", 1)], "not midnight"),
        ([("2024-01-02T05:00:00", "A", 1)], "UTC offset"),
        ([("2024-01-02T05:00:00Z", "A", 1)] * 2, "two bars"),
        ([("2024-01-02T05:00:00Z", "A", 0)], "has the price 0.0"),
        ([("2024-01-02T05:00:00Z", "A", "inf")], "has the price inf"),
        ([("2024-01-02T05:00:00Z", "A", "abc")], "abc"),
        ([("2024-01-02T05:00:00Z", "B", 1)], "no prices at all for A"),
    ],
)
def test_bad_prices_are_refused(tmp_path, bars, message):
    with pytest.raises(RiskInputError, match=message):
        load_prices(prices_file(tmp_path, *bars), ["A"], ZONE)


def test_parquet_and_csv_give_the_same_history(tmp_path):
    files = example(tmp_path)
    frame = pd.read_csv(files.prices, parse_dates=["ts"])
    frame["ts"] = frame["ts"].dt.as_unit("us")
    parquet = tmp_path / "prices.parquet"
    frame.to_parquet(parquet)
    symbols = ["ALFA-X", "CRGO-X"]
    first, second = (load_prices(p, symbols, ZONE) for p in (files.prices, parquet))
    pd.testing.assert_frame_equal(first.table, second.table, check_column_type=False)
    assert first.missing == second.missing


def test_numeric_and_na_tickers_stay_text(tmp_path):
    path = prices_file(
        tmp_path, ("2024-01-02T05:00:00Z", "0700", 1), ("2024-01-02T05:00:00Z", "NA", 2)
    )
    assert load_prices(path, ["0700", "NA"], ZONE).table.iloc[0].tolist() == [1.0, 2.0]


def test_missing_price_removes_the_date_and_both_returns():
    history = build_history(
        table(A=[100.0, 110.0, 121.0, 133.1, 146.41], B=[50.0, 60.0, NAN, 30.0, 33.0])
    )
    days = list(history.table.index)
    (gap,) = history.missing
    assert (gap.symbol, gap.dates) == ("B", (days[2],))
    assert history.excluded_dates == (days[2],)
    # Into the gap and out of it: two returns are gone for both symbols.
    assert list(history.daily_returns.index) == [days[1], days[4]]
    assert history.daily_returns["B"].tolist() == pytest.approx([0.2, 0.1])
    # The value path keeps the move across the gap: 60 -> 30.
    assert list(history.chained_returns.index) == [days[1], days[3], days[4]]
    assert history.chained_returns["B"].tolist() == pytest.approx([0.2, -0.5, 0.1])


def test_missing_price_is_never_filled():
    history = build_history(table(A=[1.0, 2.0, 3.0], B=[5.0, NAN, 6.0]))
    assert np.isnan(history.table["B"].iloc[1])
    assert len(history.prices) == 2
    assert history.daily_returns.empty


def test_empty_close_is_a_missing_price(tmp_path):
    path = prices_file(
        tmp_path, ("2024-01-02T05:00:00Z", "A", 1), ("2024-01-03T05:00:00Z", "A", "")
    )
    (gap,) = load_prices(path, ["A"], ZONE).missing
    assert gap.dates == (dt.date(2024, 1, 3),)


def test_week_without_any_prices_is_reported():
    prices = table(A=[float(i) for i in range(1, 21)])
    history = build_history(prices.drop(index=prices.index[5:10]))
    (gap,) = history.missing
    assert gap.symbol is None
    assert gap.dates == tuple(prices.index[5:10])
    # The return across the week is not a daily return.
    assert prices.index[10] not in history.daily_returns.index


def test_short_common_gap_counts_as_holidays():
    prices = table(A=[float(i) for i in range(1, 21)])
    history = build_history(prices.drop(index=prices.index[5:7]))
    assert history.missing == ()
    assert history.quiet_weekdays == 2


def write_settings(tmp_path, text):
    path = tmp_path / "settings.toml"
    path.write_text('base_currency = "USD"\nbenchmark = "B"\n' + text)
    return path


def test_settings_defaults_and_exact_confidence(tmp_path):
    settings = load_settings(write_settings(tmp_path, "confidences = [0.99, 0.95]"))
    assert settings.confidences == (D("0.95"), D("0.99"))
    assert (settings.backtest_window, settings.timezone) == (250, ZONE)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("bench = 1", "unknown settings: bench"),
        ("confidences = [95]", "between"),
        ("confidences = [0.95, 0.95]", "different"),
        ("confidences = []", "different"),
        ("backtest_window = 1", "at least 2"),
        ("backtest_window = true", "wrong type"),
        ("backtest_window = ", "settings.toml"),
        ("[[scenario]]\nname = 'x'\nshock = 1", "unknown settings: shock"),
        ("[[scenario]]\nname = 'x'", "exactly one"),
        ("[[scenario]]\nname = 'x'\ndefault = -0.1\nbenchmark = -0.2", "exactly one"),
        ("[[scenario]]\nname = 'x'\ndefault = -1.5", "more than 100%"),
        ("[[scenario]]\nname = 'x'\nfrom = 2024-01-02", "to is missing"),
        ("[[scenario]]\nname = 'x'\nfrom = 2024-01-02\nto = 2024-01-02", "before"),
        (
            "[[scenario]]\nname = 'x'\nfrom = 2024-01-02T00:00:00Z\nto = 2024-01-03",
            "without a time",
        ),
    ],
)
def test_bad_settings_are_refused(tmp_path, text, message):
    with pytest.raises(RiskInputError, match=message):
        load_settings(write_settings(tmp_path, text))
