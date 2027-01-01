import re
import shlex
from html.parser import HTMLParser
from pathlib import Path

import pytest

from risk.analysis import analyse
from risk.charts import nice_step
from risk.cli import main
from risk.io import Settings, build_history
from risk.report import render_html, render_text, verdict
from risk.stress import Scenario
from risk.var import Method, backtest

from helpers import HAND_HOLDINGS, HAND_SETTINGS, NAN, D, example, hand_history, report_args, table

ROOT = Path(__file__).parent.parent


def without_gaps(files):
    """Drop every date that lacks a price for one symbol, so that no single price is missing."""
    lines = files.prices.read_text().splitlines(keepends=True)
    gaps = ("2023-07-31", "2023-08-01", "2023-08-02", "2024-07-16")
    kept = [line for line in lines if not line.startswith(gaps)]
    files.prices.write_text("".join(kept))


def test_missing_price_is_visible_everywhere(tmp_path, capsys):
    files, out = example(tmp_path), tmp_path / "report.html"
    assert main(report_args(files, out)) == 3
    captured = capsys.readouterr()
    assert captured.out.startswith("WARNING  4 of 780 dates excluded")
    assert "WARNING  ECHO-X: no price on 1 date(s): 2024-07-16" in captured.out
    assert "--allow-missing" in captured.err
    html = out.read_text()
    assert "ECHO-X: no price on 1 date(s): 2024-07-16" in html
    # The warning is the first section of the page.
    assert html.index('id="missing-prices"') < html.index("<section>")


def test_allow_missing_changes_only_the_exit_code(tmp_path, capsys):
    files, out = example(tmp_path), tmp_path / "report.html"
    assert main([*report_args(files, out), "--allow-missing"]) == 0
    assert capsys.readouterr().out.startswith("WARNING")
    assert 'id="missing-prices"' in out.read_text()


def test_one_deleted_row_is_reported(tmp_path, capsys):
    files, out = example(tmp_path), tmp_path / "report.html"
    lines = files.prices.read_text().splitlines(keepends=True)
    lines.remove(next(line for line in lines if line.startswith("2023-05-10") and "BRVO-X" in line))
    files.prices.write_text("".join(lines))
    assert main(report_args(files, out)) == 3
    assert "BRVO-X: no price on 1 date(s): 2023-05-10" in capsys.readouterr().out


def test_complete_prices_give_no_warning(tmp_path, capsys):
    files, out = example(tmp_path), tmp_path / "report.html"
    # Three weekdays in a row without any price are still a gap, so end the file before them.
    lines = files.prices.read_text().splitlines(keepends=True)
    files.prices.write_text("".join(line for line in lines if line < "2023-07-31" or "ts" in line))
    settings = files.settings.read_text()
    files.settings.write_text(settings[: settings.rindex("[[scenario]]")])
    assert main(report_args(files, out)) == 0
    assert "WARNING" not in capsys.readouterr().out
    assert 'id="missing-prices"' not in out.read_text()


def test_dates_missing_for_all_symbols_are_still_reported(tmp_path, capsys):
    files = example(tmp_path)
    without_gaps(files)
    assert main(report_args(files, tmp_path / "report.html")) == 3
    assert "All symbols (3 or more weekdays in a row)" in capsys.readouterr().out


def test_prices_missing_at_the_end_change_the_valuation_date():
    history = build_history(
        table(A=[100.0, 110.0, 99.0, 108.9, 120.0], B=[5.0, 5.5, 5.0, 5.2, NAN])
    )
    report = analyse(HAND_HOLDINGS, history, HAND_SETTINGS)
    assert str(report.valuation_date) == "2024-01-04"
    assert "not on the latest date 2024-01-05" in report.missing_warnings[-1]


def test_short_sample_notes():
    report = analyse(HAND_HOLDINGS, hand_history(), HAND_SETTINGS)
    assert report.backtests == ()
    text = " ".join(report.other_warnings)
    assert "too few for 99.0% historical VaR" in text
    assert "No VaR backtest" in text
    assert "Not run" in render_html(report, [])


def test_method_and_assumptions_are_printed(tmp_path):
    files, out = example(tmp_path), tmp_path / "report.html"
    main(report_args(files, out))
    html = out.read_text()
    section = html[html.index("Method and assumptions") :]
    for statement in (
        "Horizon one trading day, confidence 95.0% and 99.0%",
        "Losses are positive",
        "k-th worst return",
        "without interpolation",
        "Simple daily returns",
        "weights are applied to every past day",
        "776 dates from 2023-01-02 to 2025-12-26 and 773 daily returns",
        "Everything is in USD",
        "Counts in the NAV with a return of zero",
        "A short gains when the price falls",
        "Normal distribution",
        "250 daily returns before it",
        "binary floating point",
        "Nothing is filled",
    ):
        assert statement in section, statement


class ExternalReferences(HTMLParser):
    def __init__(self):
        super().__init__()
        self.found = []

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "link", "img", "iframe"}:
            self.found.append(tag)
        self.found += [name for name, _ in attrs if name in {"src", "href", "xlink:href"}]


def test_html_is_static_self_contained_and_has_all_modes(tmp_path):
    out = tmp_path / "report.html"
    main(report_args(example(tmp_path), out))
    html = out.read_text()
    parser = ExternalReferences()
    parser.feed(html)
    assert parser.found == []
    assert "url(" not in html
    assert "@import" not in html
    assert "@media screen and (prefers-color-scheme: dark)" in html
    assert "@media print" in html


def test_the_same_input_gives_the_same_report(tmp_path):
    files = example(tmp_path)
    outs = [tmp_path / "a.html", tmp_path / "b.html"]
    for out in outs:
        main(report_args(files, out))
    assert outs[0].read_bytes() == outs[1].read_bytes()


def test_text_from_the_input_is_escaped():
    settings = Settings("USD", "A", scenarios=(Scenario("<script>x</script>", default=D(0)),))
    html = render_html(analyse(HAND_HOLDINGS, hand_history(), settings), [])
    assert "<script" not in html
    assert "&lt;script&gt;" in html


def test_verdict():
    values = [0.0] * 5 + [-0.1 * 1.1**i for i in range(20)]
    result = backtest(table(x=values)["x"], D("0.95"), Method.HISTORICAL, 5)
    assert verdict(result) == "Rejected: too many"
    result = backtest(table(x=[0.001] * 300)["x"], D("0.95"), Method.HISTORICAL, 5)
    assert verdict(result) == "Rejected: too few"


@pytest.mark.parametrize(("span", "step"), [(1.0, 0.5), (0.37, 0.1), (0.04, 0.01), (7, 2)])
def test_axis_steps_are_round(span, step):
    assert nice_step(span) == pytest.approx(step)


@pytest.mark.parametrize(
    ("name", "old", "new", "message"),
    [
        ("positions", "ECHO-X,1500.5,USD", "ECHO-X,1500.5,EUR", "ECHO-X (EUR)"),
        ("settings", "BENCH-X", "OTHER", "no prices at all for OTHER"),
    ],
)
def test_input_errors_exit_with_1(tmp_path, capsys, name, old, new, message):
    files, out = example(tmp_path), tmp_path / "report.html"
    path = getattr(files, name)
    path.write_text(path.read_text().replace(old, new))
    assert main(report_args(files, out)) == 1
    assert message in capsys.readouterr().err
    assert not out.exists()


def test_missing_file_exits_with_1(tmp_path, capsys):
    files = example(tmp_path)
    files.prices.unlink()
    assert main(report_args(files, tmp_path / "report.html")) == 1
    assert "error:" in capsys.readouterr().err


def test_committed_example_is_the_generated_one(tmp_path):
    files = example(tmp_path)
    for path in (files.positions, files.prices, files.settings):
        assert path.read_bytes() == (ROOT / "examples" / path.name).read_bytes(), path.name


def test_readme_shows_the_real_demo_output(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["demo"]) == 0
    output = capsys.readouterr().out.strip()
    readme = (ROOT / "README.md").read_text()
    assert f"```text\n{output}\n```" in readme


def test_readme_command_works(tmp_path, monkeypatch, capsys):
    readme = (ROOT / "README.md").read_text()
    block = next(
        block for block in re.findall(r"```bash\n(.*?)```", readme, re.S) if "risk report" in block
    )
    args = shlex.split(block.split("risk report", 1)[1].replace("\\\n", " "))
    monkeypatch.chdir(ROOT)
    out = tmp_path / "report.html"
    args[args.index("--out") + 1] = str(out)
    assert main(["report", *args]) == 3
    assert out.exists()
    capsys.readouterr()


def test_text_summary_puts_warnings_first():
    report = analyse(HAND_HOLDINGS, hand_history(), HAND_SETTINGS)
    assert render_text(report).startswith("NOTE")
