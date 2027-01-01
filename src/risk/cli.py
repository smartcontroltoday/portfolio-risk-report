"""Command line. Exit codes: 0 report written, 1 input error, 2 wrong usage, 3 prices missing."""

import argparse
import hashlib
import sys
from collections.abc import Sequence
from pathlib import Path

from risk import __version__
from risk.analysis import analyse
from risk.errors import RiskInputError
from risk.io import load_positions, load_prices, load_settings
from risk.report import InputFile, render_html, render_text
from risk.synthetic import write_example

EXIT_OK, EXIT_INPUT_ERROR, EXIT_MISSING_PRICES = 0, 1, 3


def create_report(
    positions: Path, prices: Path, settings_path: Path, out: Path, *, allow_missing: bool
) -> int:
    settings = load_settings(settings_path)
    holdings = load_positions(positions, settings.base_currency)
    symbols = list(dict.fromkeys([*holdings.quantities, settings.benchmark]))
    history = load_prices(prices, symbols, settings.timezone)
    report = analyse(holdings, history, settings)
    inputs = [
        InputFile(path.name, hashlib.sha256(path.read_bytes()).hexdigest())
        for path in (positions, prices, settings_path)
    ]
    html = render_html(report, inputs)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(render_text(report))
    print(f"\nReport: {out}")
    if report.missing_warnings and not allow_missing:
        print(
            f"Exit code {EXIT_MISSING_PRICES}: prices are missing (see WARNING above). "
            "Use --allow-missing to accept this.",
            file=sys.stderr,
        )
        return EXIT_MISSING_PRICES
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="risk", description="Portfolio risk report")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    report = commands.add_parser(
        "report",
        help="write the HTML report and print a summary",
        epilog="Exit codes: 0 written, 1 input error, 2 wrong usage, "
        "3 written, but prices are missing.",
    )
    report.add_argument(
        "--positions", type=Path, required=True, help="CSV: symbol,quantity,currency"
    )
    report.add_argument("--prices", type=Path, required=True, help="daily bars, .csv or .parquet")
    report.add_argument("--settings", type=Path, required=True, help="TOML file")
    report.add_argument("--out", type=Path, default=Path("risk_report.html"))
    report.add_argument(
        "--allow-missing",
        action="store_true",
        help="exit with 0 although prices are missing; the warnings stay",
    )

    demo = commands.add_parser("demo", help="generate the synthetic example and report on it")
    demo.add_argument("--out", type=Path, default=Path("demo_output"), help="directory")
    example = commands.add_parser("example", help="only write the synthetic example files")
    example.add_argument("--out", type=Path, default=Path("examples"), help="directory")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "report":
            return create_report(
                args.positions,
                args.prices,
                args.settings,
                args.out,
                allow_missing=args.allow_missing,
            )
        files = write_example(args.out)
        if args.command == "example":
            return EXIT_OK
        # The example has gaps on purpose, so the demo accepts them.
        return create_report(
            files.positions,
            files.prices,
            files.settings,
            args.out / "report.html",
            allow_missing=True,
        )
    except (RiskInputError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_INPUT_ERROR
