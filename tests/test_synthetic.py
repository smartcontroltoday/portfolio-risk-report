import numpy as np

from risk.synthetic import GAPS, SESSIONS, VOLATILE, generate_bars, weekdays


def test_bars_follow_the_contract():
    bars = generate_bars()
    assert list(bars.columns) == ["ts", "symbol", "open", "high", "low", "close", "volume"]
    assert str(bars["ts"].dt.tz) == "UTC"
    assert not bars.isna().any().any()
    assert not bars.duplicated(["symbol", "ts"]).any()
    assert bars[["symbol", "ts"]].equals(bars[["symbol", "ts"]].sort_values(["symbol", "ts"]))
    assert (bars["high"] >= bars[["open", "close"]].max(axis=1)).all()
    assert (bars["low"] <= bars[["open", "close"]].min(axis=1)).all()


def test_example_has_gaps_and_a_volatile_period():
    bars = generate_bars()
    counts = bars["symbol"].value_counts()
    assert {s: SESSIONS - n for s, n in counts.items() if n < SESSIONS} == {
        symbol: len(rows) for symbol, rows in GAPS.items()
    }
    returns = bars[bars["symbol"] == "BENCH-X"]["close"].pct_change().to_numpy()
    calm = np.delete(returns, np.r_[0, VOLATILE])
    assert returns[VOLATILE].std() > 2 * calm.std()


def test_sessions_are_weekdays():
    assert all(day.weekday() < 5 for day in weekdays(generate_bars()["ts"].iloc[0].date(), 20))
