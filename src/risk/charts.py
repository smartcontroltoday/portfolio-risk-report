"""Inline SVG charts. No scripts: hover text uses the SVG title element.

Colours are CSS classes, so one file works in light mode, dark mode and print.
"""

import datetime as dt
import math
from collections.abc import Sequence

import pandas as pd
from markupsafe import Markup

from risk.metrics import drawdowns
from risk.var import Backtest

WIDTH, LEFT, RIGHT, TOP, BOTTOM = 860, 56, 108, 14, 26
type Line = tuple[str, str, pd.Series]  # CSS class, label at the end of the line, values


def nice_step(span: float, ticks: int = 4) -> float:
    raw = span / ticks
    power = 10.0 ** math.floor(math.log10(raw))
    return next(factor * power for factor in (1, 2, 5, 10) if factor * power >= raw)


class Plot:
    """Maps dates and values to pixels and collects SVG elements."""

    def __init__(self, dates: Sequence[dt.date], low: float, high: float, height: int) -> None:
        self.first, self.last = dates[0], dates[-1]
        step = nice_step((high - low) or 1.0)
        self.low = math.floor(low / step + 1e-9) * step
        self.high = math.ceil(high / step - 1e-9) * step
        self.height = height
        self.parts: list[Markup] = []
        for i in range(round((self.high - self.low) / step) + 1):
            value = self.low + i * step
            self._grid(value, f"{value:.1%}" if step < 0.01 else f"{value:.0%}")
        for year in range(self.first.year, self.last.year + 1):
            for month in (1, 7):
                day = dt.date(year, month, 1)
                if self.first <= day <= self.last:
                    self.text(self.x(day), height - 8, f"{day:%b %Y}", "middle")

    def x(self, day: dt.date) -> float:
        span = max((self.last - self.first).days, 1)
        return LEFT + (day - self.first).days / span * (WIDTH - LEFT - RIGHT)

    def y(self, value: float) -> float:
        share = (value - self.low) / (self.high - self.low)
        return self.height - BOTTOM - share * (self.height - TOP - BOTTOM)

    def text(self, x: float, y: float, text: str, anchor: str = "start") -> None:
        self.parts.append(
            Markup('<text x="{:.1f}" y="{:.1f}" text-anchor="{}">{}</text>').format(
                x, y, anchor, text
            )
        )

    def _grid(self, value: float, label: str) -> None:
        y = self.y(value)
        css = "axis" if abs(value) < 1e-12 else "grid"
        self.parts.append(
            Markup('<line class="{}" x1="{}" x2="{}" y1="{:.1f}" y2="{:.1f}"/>').format(
                css, LEFT, WIDTH - RIGHT, y, y
            )
        )
        self.text(LEFT - 8, y + 4, label, "end")

    def line(self, css: str, values: pd.Series) -> None:
        points = " ".join(
            f"{self.x(day):.1f},{self.y(value):.1f}"
            for day, value in zip(values.index, values, strict=True)
        )
        self.parts.append(Markup('<polyline class="line {}" points="{}"/>').format(css, points))

    def area(self, css: str, values: pd.Series) -> None:
        base = f"{self.y(0):.1f}"
        points = " ".join(
            f"{self.x(day):.1f},{self.y(value):.1f}"
            for day, value in zip(values.index, values, strict=True)
        )
        start, end = f"{self.x(values.index[0]):.1f}", f"{self.x(values.index[-1]):.1f}"
        self.parts.append(
            Markup('<polygon class="area {}" points="{},{} {} {},{}"/>').format(
                css, start, base, points, end, base
            )
        )

    def excluded(self, dates: Sequence[dt.date]) -> None:
        """Marks dates without complete prices at the bottom edge of the plot."""
        y = self.height - BOTTOM
        for day in dates:
            self.parts.append(
                Markup(
                    '<path class="gap" d="M{x:.1f} {top:.1f}l4 7h-8z">'
                    "<title>{day}: excluded, missing price</title></path>"
                ).format(x=self.x(day), top=y - 7, day=day)
            )

    def dot(self, day: dt.date, value: float, title: str) -> None:
        self.parts.append(
            Markup(
                '<circle class="exception" cx="{:.1f}" cy="{:.1f}" r="4"><title>{}</title></circle>'
            ).format(self.x(day), self.y(value), title)
        )

    def end_labels(self, labels: Sequence[tuple[str, float]]) -> None:
        """Labels at the right end, kept at least 14 pixels apart."""
        previous = -math.inf
        for text, value in sorted(labels, key=lambda item: -item[1]):
            previous = max(self.y(value) + 4, previous + 14)
            self.text(WIDTH - RIGHT + 6, previous, text)

    def render(self, title: str) -> Markup:
        return Markup('<svg viewBox="0 0 {} {}" role="img" aria-label="{}">{}</svg>').format(
            WIDTH, self.height, title, Markup("").join(self.parts)
        )


def growth_chart(path: pd.Series, benchmark: pd.Series, gaps: Sequence[dt.date]) -> Markup:
    ours, theirs = path - 1.0, benchmark - 1.0
    plot = Plot(
        list(path.index), min(ours.min(), theirs.min()), max(ours.max(), theirs.max()), height=250
    )
    plot.line("s2", theirs)
    plot.line("s1", ours)
    plot.excluded(gaps)
    plot.end_labels(
        [
            (f"Portfolio {ours.iloc[-1]:+.0%}", ours.iloc[-1]),
            (f"Bench. {theirs.iloc[-1]:+.0%}", theirs.iloc[-1]),
        ]
    )
    return plot.render("Cumulative return of the hypothetical portfolio and the benchmark")


def drawdown_chart(path: pd.Series, gaps: Sequence[dt.date]) -> Markup:
    below = drawdowns(path)
    plot = Plot(list(path.index), min(float(below.min()), -0.001), 0.0, height=170)
    plot.area("s1", below)
    plot.line("s1", below)
    plot.excluded(gaps)
    return plot.render("Drawdown of the hypothetical portfolio")


def backtest_chart(result: Backtest) -> Markup:
    limit = -result.estimates
    lowest = min(float(result.returns.min()), float(limit.min()))
    plot = Plot(
        list(result.returns.index), lowest, max(float(result.returns.max()), 0.001), height=240
    )
    for day, value in zip(result.returns.index, result.returns, strict=True):
        plot.parts.append(
            Markup(
                '<line class="bar" x1="{0:.1f}" x2="{0:.1f}" y1="{1:.1f}" y2="{2:.1f}"/>'
            ).format(plot.x(day), plot.y(0), plot.y(value))
        )
    plot.line("s2", limit)
    for day in result.exceptions:
        plot.dot(
            day,
            float(result.returns[day]),
            f"{day}: loss {-result.returns[day]:.2%}, VaR {result.estimates[day]:.2%}",
        )
    plot.end_labels([(f"VaR {result.estimates.iloc[-1]:.2%}", float(limit.iloc[-1]))])
    name = f"{result.confidence:.1%} {result.method} VaR backtest"
    return plot.render(name)
