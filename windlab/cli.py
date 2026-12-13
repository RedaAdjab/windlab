"""Command-line entry point for repeatable WindLab analyses."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from windlab.anomalies import anomaly_benchmark
from windlab.demo import write_demo_uplinks
from windlab.exploration import build_exploration_tables, save_exploration_tables
from windlab.forecasting import summarize_forecast, walk_forward_forecast
from windlab.imputation import benchmark_imputation
from windlab.io import load_records
from windlab.qc import build_master_grid, classify_records, quality_summary
from windlab.reference import compare_reference
from windlab.reporting import save_reporting_results, simulate_reporting


def _read_frame(path: str) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["grid_time", "received_at"])


def _qc(source: str, output_dir: Path, period: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    records = load_records(source)
    classified = classify_records(records)
    grid = build_master_grid(classified, period_seconds=period)
    output_dir.mkdir(parents=True, exist_ok=True)
    classified.to_csv(output_dir / "records_qc.csv", index=False)
    grid.to_csv(output_dir / "master_grid.csv", index=False)
    quality_summary(classified, grid).to_csv(output_dir / "quality_summary.csv", index=False)
    return classified, grid


def _analysis_input(grid: pd.DataFrame) -> pd.DataFrame:
    data = grid.copy()
    invalid = {"failed_read", "out_of_range", "gust_below_speed", "possible_stuck", "possible_spike"}
    flags = data.get("quality_flags", pd.Series("", index=data.index)).fillna("")
    rejected = flags.map(lambda value: bool(invalid.intersection(filter(None, str(value).split(";")))))
    if "grid_status" in data:
        rejected |= data["grid_status"].ne("observed")
    for field in ("wind_speed", "wind_direction", "gust", "temperature"):
        if field in data:
            data.loc[rejected, field] = pd.NA
    return data


def run_project(source: str, output_dir: str | Path, period: int = 20, holdout_days: int = 3) -> None:
    destination = Path(output_dir)
    _, grid = _qc(source, destination / "quality", period)
    usable = _analysis_input(grid)
    save_exploration_tables(
        build_exploration_tables(usable), destination / "exploration"
    )
    pd.concat(
        [
            benchmark_imputation(usable, field="wind_speed"),
            benchmark_imputation(usable, field="wind_direction"),
        ],
        ignore_index=True,
    ).to_csv(destination / "imputation_benchmark.csv", index=False)
    anomaly_benchmark(usable.dropna(subset=["wind_speed"])).to_csv(
        destination / "anomaly_benchmark.csv", index=False
    )
    predictions = walk_forward_forecast(grid, holdout_days=holdout_days)
    predictions.to_csv(destination / "forecast_predictions.csv", index=False)
    summarize_forecast(predictions).to_csv(destination / "forecast_metrics.csv", index=False)
    save_reporting_results(simulate_reporting(usable, base_period_seconds=period), destination)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="windlab",
        description="Quality-control and analysis tools for 20-second wind-node telemetry.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser("demo", help="Generate deterministic synthetic TTN uplinks")
    demo.add_argument("--output", default="data/demo.jsonl")
    demo.add_argument("--days", type=int, default=10)
    demo.add_argument("--seed", type=int, default=42)

    qc = subparsers.add_parser("qc", help="Flag raw records and construct a counter-based grid")
    qc.add_argument("input")
    qc.add_argument("--output-dir", default="results/quality")
    qc.add_argument("--period-seconds", type=int, default=20)

    for name, help_text in (
        ("explore", "Write exploratory wind statistics"),
        ("impute", "Benchmark artificial-gap imputation"),
        ("anomalies", "Benchmark synthetic anomaly detection"),
        ("forecast", "Run chronological wind-speed forecasting baselines"),
        ("reporting", "Replay reporting policies and estimate airtime/energy"),
    ):
        command = subparsers.add_parser(name, help=help_text)
        command.add_argument("input", help="QC master_grid.csv")
        command.add_argument("--output-dir", default=f"results/{name}")
        if name == "forecast":
            command.add_argument("--holdout-days", type=int, default=3)
        if name == "impute":
            command.add_argument("--field", default="wind_speed")

    run = subparsers.add_parser("run", help="Run the full pipeline from a raw TTN export")
    run.add_argument("input")
    run.add_argument("--output-dir", default="results")
    run.add_argument("--period-seconds", type=int, default=20)
    run.add_argument("--holdout-days", type=int, default=3)

    reference = subparsers.add_parser("compare-reference", help="Align sensor and reference CSV data")
    reference.add_argument("sensor")
    reference.add_argument("reference")
    reference.add_argument("--output", default="results/reference_comparison.csv")
    reference.add_argument("--sensor-time", default="grid_time")
    reference.add_argument("--reference-time", default="timestamp")
    reference.add_argument("--tolerance", default="10min")
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.command == "demo":
        count = write_demo_uplinks(args.output, args.days, args.seed)
        print(f"Wrote {count} synthetic TTN uplinks to {args.output}")
        return
    if args.command == "run":
        run_project(args.input, args.output_dir, args.period_seconds, args.holdout_days)
        print(f"Analysis outputs written to {args.output_dir}")
        return
    if args.command == "qc":
        _qc(args.input, Path(args.output_dir), args.period_seconds)
        print(f"QC outputs written to {args.output_dir}")
        return
    if args.command == "compare-reference":
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        compare_reference(
            pd.read_csv(args.sensor),
            pd.read_csv(args.reference),
            args.sensor_time,
            args.reference_time,
            args.tolerance,
        ).to_csv(output, index=False)
        print(f"Reference comparison written to {output}")
        return

    frame = _read_frame(args.input)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if args.command == "explore":
        save_exploration_tables(build_exploration_tables(frame), output)
    elif args.command == "impute":
        benchmark_imputation(frame, args.field).to_csv(output / "imputation_benchmark.csv", index=False)
    elif args.command == "anomalies":
        anomaly_benchmark(frame.dropna(subset=["wind_speed"])).to_csv(
            output / "anomaly_benchmark.csv", index=False
        )
    elif args.command == "forecast":
        predictions = walk_forward_forecast(frame, args.holdout_days)
        predictions.to_csv(output / "forecast_predictions.csv", index=False)
        summarize_forecast(predictions).to_csv(output / "forecast_metrics.csv", index=False)
    elif args.command == "reporting":
        save_reporting_results(simulate_reporting(frame), output)
    print(f"Analysis outputs written to {output}")


if __name__ == "__main__":
    main()
