# Architecture

## Modules

| Module | Task |
|---|---|
| `io.py` | Reads and validates the three inputs, finds missing prices, derives the return tables |
| `metrics.py` | Volatility, beta, correlation, drawdown, concentration |
| `var.py` | VaR, expected shortfall, rolling VaR, Kupiec's test |
| `stress.py` | Scenario definitions and their profit or loss |
| `analysis.py` | Combines the above into one immutable `RiskReport`; writes the warnings and conventions |
| `report.py`, `charts.py`, `templates/` | HTML page, SVG charts and text summary from a `RiskReport` |
| `cli.py` | Commands and exit codes |
| `synthetic.py` | Generator of the example |

`metrics.py` and `var.py` know nothing about files. `report.py` does no risk calculations. So the
formulas can be tested with numbers worked out by hand, and the HTML and the CLI cannot disagree.

## Trade-offs

### Today's weights instead of historical holdings
The input is a list of positions, not a list of trades, so the past holdings are unknown. The question
answered is "how would today's portfolio have behaved?", which is the usual basis of historical
simulation. The cost: the total return and the drawdown are hypothetical, and the report says so next to
the chart. Fixed weights mean daily rebalancing. Fixed quantities would be an alternative, but then the
risk in the early history would be that of a differently composed portfolio.

### Exclude a date for all symbols
Three options were considered for a missing price:

- Fill it with the last price. This invents a zero return followed by a double one.
- Use pairwise samples for each statistic. This keeps more data, but each number then describes a different
  period, and a correlation matrix built this way can be inconsistent.
- Exclude the date for all symbols. This loses data but every statistic uses one sample.

The third was chosen. One missing price costs two daily returns. A symbol with a short history shortens the
sample of the whole portfolio; the warning shows by how much.

### Two return series
`daily_returns` contains only returns between neighbouring sessions. VaR, volatility, beta and correlation
need that, because a three-day move is not a one-day observation. `chained_returns` also contains the
moves across gaps. The value path needs that, or a crash during a gap would disappear from the drawdown.

### Quantile without interpolation
Interpolating methods give a smoother VaR, but the result is a return that never happened, and libraries
disagree on the formula. The k-th worst return can be looked up in the data. `n * (1 - confidence)` is
computed in `Decimal`: in binary floating point 100 * (1 - 0.95) is slightly above 5 and would round up to 6.

### Expected shortfall with a fractional tail
With 523 returns at 99% the tail has 5.23 observations. The sixth worst return counts with the weight 0.23.
This keeps ES at or above VaR, which a property-based test checks.

### Decimal and float
Position values, net asset value, exposure and stress results are `Decimal`. Prices arrive as doubles; the
shortest decimal that identifies the double is used, which is the quoted price for normal price lengths.
Statistics are `float64`: they are estimates with sampling errors far larger than rounding errors.

### Simple returns
Portfolio returns are weighted sums of simple returns. This is exact for simple returns and only
approximate for log returns.

### Exit code 3
A scheduled job usually looks at the exit code and nothing else. A separate code for "written, but prices are
missing" makes the gap visible there, and `--allow-missing` records the decision to accept it.

### No SciPy
The chi-squared distribution with one degree of freedom has a closed form, `erfc(sqrt(x / 2))`, and the normal
quantile is in the standard library.

### Static HTML
No JavaScript and no chart library. The page works offline, in mail attachments and in print, and a content
security policy in the page blocks scripts and external resources. The cost is the lack of a
crosshair on the line charts; exceptions and excluded dates have hover text, and the exception dates are
also listed below the charts. The page has no creation time, so the same input gives the same bytes. The
SHA-256 of each input file identifies the data.
