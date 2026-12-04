"""Command-line entry point: energy-forecast <command>.

fetch     download and cache the public raw sources (needs network the first time)
prepare   build the aligned half-hourly panel and the data-quality report
backtest  run the monthly rolling-origin backtest and write forecasts.parquet
train     train and store the main model as a versioned artifact
analyse   write metrics, segments, cost and figures from forecasts.parquet
pipeline  prepare -> backtest -> analyse -> train, from the cached raw data
"""

from __future__ import annotations

import argparse
import json

from energy_forecast.backtest.metrics import load_forecasts
from energy_forecast.backtest.report import write_results
from energy_forecast.backtest.run import main as run_backtest_main
from energy_forecast.backtest.smoke import main as smoke_main
from energy_forecast.data.fetch import main as fetch_main
from energy_forecast.data.prepare import build as prepare_build
from energy_forecast.models.store import train_and_store


def cmd_fetch(_: argparse.Namespace) -> None:
    fetch_main()


def cmd_prepare(_: argparse.Namespace) -> None:
    df = prepare_build()
    print(f"panel rows: {len(df)}")


def cmd_backtest(_: argparse.Namespace) -> None:
    fc = run_backtest_main()
    print(f"forecast rows: {len(fc)}, days: {fc['local_date'].nunique()}")


def cmd_train(_: argparse.Namespace) -> None:
    print(json.dumps(train_and_store(), indent=2))


def cmd_analyse(_: argparse.Namespace) -> None:
    fc, excluded = load_forecasts(return_excluded=True)
    out = write_results(fc, excluded=excluded)
    print(json.dumps(out["metrics"], indent=2))


def cmd_monitor(args: argparse.Namespace) -> None:
    from datetime import date as _date

    from energy_forecast.monitoring.run import run_monitor

    as_of = _date.fromisoformat(args.as_of) if args.as_of else None
    report = run_monitor(as_of)
    print(
        json.dumps(
            {"as_of": report["as_of"], "alerts": report["alerts"], "rolling": report["rolling"]}, indent=2
        )
    )


def cmd_smoke(_: argparse.Namespace) -> None:
    raise SystemExit(smoke_main())


def cmd_pipeline(args: argparse.Namespace) -> None:
    cmd_prepare(args)
    cmd_backtest(args)
    cmd_analyse(args)
    cmd_train(args)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="energy-forecast", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="command", required=True)
    for name, fn, helptext in [
        ("fetch", cmd_fetch, "download and cache raw sources"),
        ("prepare", cmd_prepare, "build the half-hourly panel"),
        ("backtest", cmd_backtest, "run the rolling-origin backtest"),
        ("train", cmd_train, "train and store the main model"),
        ("analyse", cmd_analyse, "write metrics, cost and figures"),
        ("pipeline", cmd_pipeline, "run prepare, backtest, analyse and train"),
        ("monitor", cmd_monitor, "daily monitoring report from stored forecasts and actuals"),
        ("smoke", cmd_smoke, "CI check: main candidate vs naive baseline on the last 120 days"),
    ]:
        sp = sub.add_parser(name, help=helptext)
        sp.set_defaults(func=fn)
    sub.choices["monitor"].add_argument(
        "--as-of", default=None, help="YYYY-MM-DD; default: last day in the panel"
    )
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
