# portfolio-risk-report

Reads a positions file and daily price history, and writes a risk report as one HTML page: volatility,
drawdown, value at risk (VaR), expected shortfall, correlation, concentration, beta, stress scenarios
and a backtest of the VaR itself.

The numbers in such a report depend on choices that are often left unsaid: what happens when a price is
missing, which quantile is meant, whether past holdings or today's weights were used. This tool prints
those choices in the report, and shows missing prices as a warning instead of filling them in.

![Top of the example report](docs/report.png)

All data in this repository is synthetic. The tickers and prices are invented. This is not financial advice.

## Quick start

You need [uv](https://docs.astral.sh/uv/). It installs Python 3.12 or newer by itself.

```bash
uv run risk demo
```

This generates the example portfolio, writes `demo_output/report.html` and prints:

```text
WARNING  4 of 780 dates excluded for all symbols because of missing prices. 6 daily returns are not used. No price was filled in.
WARNING  CRGO-X: no price on 3 date(s): 2023-07-31, 2023-08-01, 2023-08-02
WARNING  ECHO-X: no price on 1 date(s): 2024-07-16

Valued on 2025-12-26, 773 daily returns since 2023-01-02, today's weights held fixed
NAV                803,949.86 USD
Gross / net        112.2% / 92.5% of NAV
Volatility         22.31% a year
Max drawdown       23.17% (2024-07-09 to 2024-09-26)
Beta               0.92 to BENCH-X
Effective number   3.7 of 5 positions

One-day loss       confidence     VaR      ES   VaR in USD
Historical              95.0%   1.68%   2.97%    13,524.77
Parametric              95.0%   2.17%   2.76%    17,471.42
Historical              99.0%   3.21%   5.70%    25,821.07
Parametric              99.0%   3.13%   3.61%    25,171.41

Stress scenario                       P&L in USD   of NAV
Benchmark falls 20%                  -147,202.43   -18.3%
CRGO-X collapses                     -233,849.99   -29.1%
Short squeeze in DLTA-X               -39,504.00    -4.9%
Repeat of the fall in summer 2024    -189,814.41   -23.6%

VaR backtest       confidence  exceptions  expected  Kupiec p
Historical              95.0%      28/523      26.1    0.7135  Not rejected
Parametric              95.0%      24/523      26.1    0.6620  Not rejected
Historical              99.0%       8/523       5.2    0.2588  Not rejected
Parametric              99.0%       7/523       5.2    0.4595  Not rejected

Report: demo_output/report.html
```

With your own files:

```bash
uv run risk report \
  --positions examples/positions.csv \
  --prices examples/prices.csv \
  --settings examples/settings.toml \
  --out demo_output/my_report.html
```

This command ends with exit code 3, because the example has gaps in its prices on purpose.

| Exit code | Meaning |
|---|---|
| 0 | Report written |
| 1 | Input error, no report written |
| 2 | Wrong command line |
| 3 | Report written, but prices are missing. `--allow-missing` turns this into 0; the warnings stay |

## Input

**Positions**, CSV. A negative quantity is a short position. `CASH` is a reserved symbol.

```csv
symbol,quantity,currency
ALFA-X,1200,USD
DLTA-X,-600,USD
CASH,60000.00,USD
```

**Prices**, CSV or Parquet, daily bars with the columns `ts, symbol, open, high, low, close, volume`. `ts` is
midnight of the session date in the exchange timezone, converted to UTC. Only `close` is used. This is
the export format of the `market-data-pipeline` project; the package itself is not needed.

**Settings**, TOML: base currency, benchmark, exchange timezone, confidence levels, backtest window and
stress scenarios. [examples/settings.toml](examples/settings.toml) shows all of them. Unknown keys are an error.

## How it works

```mermaid
flowchart LR
    P[positions.csv] --> IO
    B[prices .csv / .parquet] --> IO
    S[settings.toml] --> IO
    IO[io: validate, find gaps] --> A[analysis]
    M[metrics] --> A
    V[var: VaR, ES, backtest] --> A
    T[stress] --> A
    A --> H[report.html]
    A --> C[CLI summary and exit code]
```

[ARCHITECTURE.md](ARCHITECTURE.md) explains the trade-offs.

## Conventions

The report prints the full list under "Method and assumptions". The main ones:

| Topic | Choice |
|---|---|
| History | Today's weights applied to every past day. This is not the track record of the account |
| Returns | Simple, daily, close to close |
| VaR and ES | One trading day; losses are positive; fraction of net asset value |
| Historical VaR | The k-th worst return, k = n x (1 - confidence) rounded up, no interpolation |
| Parametric VaR | Normal distribution, sample mean and sample standard deviation |
| Missing price | The date is excluded for all symbols, with the return into it and the return out of it |
| Short positions | Negative value and weight; concentration uses absolute values |
| Cash | Part of net asset value, return of zero |
| Currency | One base currency. Any other currency is refused |
| Number types | `Decimal` for quantities, position values and stress results; floats for statistics |

## Design decisions

- **Missing prices cost data, not accuracy.** A forward fill would add a zero return and then a jump, which
  distorts volatility and correlation. Here the dates are dropped and listed at the top of the report.
- **A loss during a gap stays visible.** Daily statistics skip the return across a gap, because it covers
  several days. The drawdown includes it.
- **The backtest is out of sample.** The VaR for a day uses only the returns before that day. A
  property-based test changes later returns and checks that earlier estimates stay the same.
- **Kupiec's test is checked against published values** from the MathWorks documentation, and by hand for
  zero exceptions and for an exception on every day.
- **The report is one static file.** No scripts and no external resources. It has light, dark and print styles.

## Known limitations

- Kupiec's test counts exceptions and ignores their timing. In the example, 7 of the 8 exceptions of the
  99% historical VaR fall between 2024-06-21 and 2024-09-04, and the test still does not reject the method.
- The backtest uses today's weights, so it tests the VaR method, not the past risk of the real account.
- There is no exchange calendar. One or two weekdays without any price count as holidays. Three or more in
  a row are reported as missing.
- Prices are used as given. Unadjusted splits look like price moves, and dividends are missing unless the
  prices are adjusted.
- All symbols share one exchange timezone. Markets that close at different hours would need more care.
- The price file has no currency column, so the tool cannot check the currency of the prices.
- Linear positions only: no options, no futures multipliers, no borrowing costs.

## Development

```bash
uv sync
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest
```

`uv run risk example` regenerates the files in `examples/` from the seeded generator in
[src/risk/synthetic.py](src/risk/synthetic.py).

## License

MIT
