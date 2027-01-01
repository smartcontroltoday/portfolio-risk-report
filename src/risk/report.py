"""Rendering: a self-contained HTML page and a text summary."""

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal

from jinja2 import Environment, PackageLoader, StrictUndefined
from markupsafe import Markup

from risk import __version__, charts
from risk.analysis import CENT, RiskReport
from risk.var import KUPIEC_SIGNIFICANCE, Backtest

NOT_AVAILABLE = "n/a"


@dataclass(frozen=True)
class InputFile:
    """Shown in the report, so that a printed page can be traced to its input."""

    name: str
    sha256: str


def money(value: Decimal) -> str:
    return f"{value.quantize(CENT):,}"


def percent(value: float | Decimal, digits: int = 2) -> str:
    return f"{value:.{digits}%}"


def number(value: float | None, digits: int = 2) -> str:
    return NOT_AVAILABLE if value is None else f"{value:.{digits}f}"


def correlation_cell(value: float | None) -> Markup:
    """Blue for positive, red for negative; the strength of the colour is the absolute value."""
    if value is None:
        return Markup("<td>{}</td>").format(NOT_AVAILABLE)
    return Markup('<td style="background:rgba({},{:.2f})">{:.2f}</td>').format(
        "37,125,224" if value >= 0 else "236,70,71", abs(value) * 0.5, value
    )


def verdict(result: Backtest) -> str:
    if not result.test.rejected:
        return "Not rejected"
    return "Rejected: too many" if len(result.exceptions) > result.expected else "Rejected: too few"


def render_html(report: RiskReport, inputs: Sequence[InputFile]) -> str:
    environment = Environment(
        loader=PackageLoader("risk"),
        autoescape=True,
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    environment.filters.update(money=money, percent=percent, number=number)
    return environment.get_template("report.html.j2").render(
        r=report,
        inputs=inputs,
        version=__version__,
        significance=KUPIEC_SIGNIFICANCE,
        correlation_cell=correlation_cell,
        verdict=verdict,
        growth=charts.growth_chart(report.path, report.benchmark_path, report.excluded_dates),
        drawdown=charts.drawdown_chart(report.path, report.excluded_dates),
        backtest_charts=[
            (result, charts.backtest_chart(result))
            for result in report.backtests
            if result.confidence == max(item.confidence for item in report.backtests)
        ],
    )


def render_text(report: RiskReport) -> str:
    """The CLI summary. Warnings come first."""
    lines = [f"WARNING  {text}" for text in report.missing_warnings]
    lines += [f"NOTE     {text}" for text in report.other_warnings]
    if lines:
        lines.append("")
    fall = report.drawdown
    lines += [
        f"Valued on {report.valuation_date}, {len(report.returns)} daily returns "
        f"since {report.first_date}, today's weights held fixed",
        f"NAV                {money(report.nav)} {report.currency}",
        f"Gross / net        {percent(report.gross / report.nav, 1)} / "
        f"{percent(report.net / report.nav, 1)} of NAV",
        f"Volatility         {percent(report.volatility)} a year",
        f"Max drawdown       {percent(fall.depth)} ({fall.peak} to {fall.trough})",
        f"Beta               {number(report.beta)} to {report.benchmark}",
        f"Effective number   {report.concentration.effective_positions:.1f} "
        f"of {len(report.positions)} positions",
        "",
        "One-day loss       confidence     VaR      ES   VaR in " + report.currency,
    ]
    lines += [
        f"{item.method.capitalize():<18} {percent(item.confidence, 1):>10} {percent(item.var):>7} "
        f"{percent(item.es):>7} {money(report.money(item.var)):>12}"
        for item in report.tail
    ]
    if report.stress:
        width = max(len(item.name) for item in report.stress)
        lines += ["", f"{'Stress scenario':<{width}} {'P&L in ' + report.currency:>14}   of NAV"]
        lines += [
            f"{item.name:<{width}} {money(item.pnl):>14} {percent(item.pnl_fraction, 1):>8}"
            for item in report.stress
        ]
    if report.backtests:
        lines += ["", "VaR backtest       confidence  exceptions  expected  Kupiec p"]
        lines += [
            f"{item.method.capitalize():<18} {percent(item.confidence, 1):>10} "
            f"{f'{len(item.exceptions)}/{item.days}':>11} {item.expected:>9.1f} "
            f"{item.test.p_value:>9.4f}  {verdict(item)}"
            for item in report.backtests
        ]
    return "\n".join(lines)
