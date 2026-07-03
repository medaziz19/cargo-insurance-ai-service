from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings
from app.services.chronos_garch import ChronosGARCH


def _load_daily_series(path: Path) -> pd.Series:
    raw = pd.read_csv(path)
    data = raw.copy()

    if "date" not in data.columns and "Date" in data.columns:
        data["date"] = pd.to_datetime(data["Date"]).dt.date
    elif "date" in data.columns:
        data["date"] = pd.to_datetime(data["date"]).dt.date
    else:
        raise ValueError("Historical dataset must contain either 'date' or 'Date'")

    if "incident_count" not in data.columns:
        if "Disruption_Occurred" in data.columns:
            data["incident_count"] = pd.to_numeric(data["Disruption_Occurred"], errors="coerce").fillna(0.0)
        else:
            raise ValueError("Historical dataset must contain 'incident_count' or 'Disruption_Occurred'")

    grouped = data.groupby("date")["incident_count"].sum().sort_index()
    daily_index = pd.date_range(start=min(grouped.index), end=max(grouped.index), freq="D")
    return grouped.reindex(daily_index.date, fill_value=0.0).astype(float)


def _metrics(prediction: np.ndarray, actual: np.ndarray) -> dict[str, float]:
    error = prediction - actual
    denom = np.maximum(np.abs(actual), 1.0)
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "bias": float(np.mean(error)),
        "mape_like": float(np.mean(np.abs(error) / denom)),
    }


def _fallback_forecast(train: np.ndarray, horizon: int) -> np.ndarray:
    baseline = float(np.mean(train[-14:])) if len(train) >= 14 else float(np.mean(train))
    slope = float(np.mean(np.diff(train[-14:]))) if len(train) > 14 else 0.0
    return np.asarray([max(0.0, baseline + (i * slope * 0.1)) for i in range(1, horizon + 1)], dtype=float)


def _baseline_forecasts(train: np.ndarray, horizon: int) -> dict[str, np.ndarray]:
    return {
        "fallback_formula": _fallback_forecast(train, horizon),
        "last14_mean": np.repeat(float(np.mean(train[-14:])), horizon),
        "last30_mean": np.repeat(float(np.mean(train[-30:])), horizon),
        "last_value": np.repeat(float(train[-1]), horizon),
    }


def _window_starts(total_days: int, horizon: int, windows: int, min_train_days: int) -> list[int]:
    latest_start = total_days - horizon
    if latest_start < min_train_days:
        raise ValueError("Not enough daily observations for the requested horizon and minimum training window")
    if windows <= 1:
        return [latest_start]
    starts = np.linspace(min_train_days, latest_start, num=windows)
    return sorted({int(round(value)) for value in starts})


def _quality_label(model_mae: float, best_baseline_mae: float, coverage: float, monte_carlo_valid: bool) -> str:
    if not monte_carlo_valid or coverage < 0.70:
        return "needs_review"
    if model_mae <= best_baseline_mae * 0.95 and 0.80 <= coverage <= 0.98:
        return "baseline_plus"
    if model_mae <= best_baseline_mae * 1.05:
        return "baseline_like"
    return "underperforming_baseline"


def _mean_metric(rows: list[dict[str, Any]], model_name: str, metric: str) -> float:
    return float(np.mean([row["point_metrics"][model_name][metric] for row in rows]))


def run_backtest(args: argparse.Namespace) -> dict[str, Any]:
    if args.disable_chronos:
        os.environ["ENABLE_CHRONOS"] = "false"
    elif args.enable_chronos:
        os.environ["ENABLE_CHRONOS"] = "true"

    get_settings.cache_clear()
    settings = get_settings()

    data_path = Path(args.data_path or settings.historical_data_path)
    output_path = Path(args.output_path or settings.forecast_backtest_report_path)
    daily = _load_daily_series(data_path)
    values = daily.values.astype(float)

    starts = _window_starts(
        total_days=len(values),
        horizon=args.horizon,
        windows=args.windows,
        min_train_days=args.min_train_days,
    )

    model = ChronosGARCH()
    model.load_chronos()

    window_reports: list[dict[str, Any]] = []
    for start in starts:
        train = values[:start]
        actual = values[start : start + args.horizon]

        model.fit_garch(train)
        forecast = model.forecast(args.horizon)
        mean = np.asarray(forecast.mean, dtype=float)
        lower = np.asarray(forecast.lower_90, dtype=float)
        upper = np.asarray(forecast.upper_90, dtype=float)
        vol = np.asarray(forecast.volatility, dtype=float)

        point_metrics = {"chronos_garch": _metrics(mean, actual)}
        for name, baseline in _baseline_forecasts(train, args.horizon).items():
            point_metrics[name] = _metrics(baseline, actual)

        mc = model.monte_carlo(args.horizon, n_sim=args.monte_carlo_scenarios)
        mc_valid = bool(
            mc["var_90"] <= mc["var_95"] <= mc["var_99"]
            and mc["expected_shortfall_95"] >= mc["var_95"]
            and 0.0 <= mc["extreme_probability"] <= 1.0
        )

        window_reports.append(
            {
                "train_end_date": str(daily.index[start - 1]),
                "test_start_date": str(daily.index[start]),
                "test_end_date": str(daily.index[start + args.horizon - 1]),
                "actual_total": float(np.sum(actual)),
                "forecast_total": float(np.sum(mean)),
                "forecast_total_error": float(np.sum(mean) - np.sum(actual)),
                "point_metrics": point_metrics,
                "interval_coverage_90": float(np.mean((actual >= lower) & (actual <= upper))),
                "actual_residual_std": float(np.std(actual - mean)),
                "actual_holdout_std": float(np.std(actual)),
                "forecast_vol_mean": float(np.mean(vol)),
                "monte_carlo": mc,
                "monte_carlo_valid": mc_valid,
            }
        )

    baseline_names = ["fallback_formula", "last14_mean", "last30_mean", "last_value"]
    baseline_summary = {
        name: {
            "mae": _mean_metric(window_reports, name, "mae"),
            "rmse": _mean_metric(window_reports, name, "rmse"),
            "bias": _mean_metric(window_reports, name, "bias"),
        }
        for name in baseline_names
    }
    best_baseline_name = min(baseline_summary, key=lambda name: baseline_summary[name]["mae"])
    model_summary = {
        "mae": _mean_metric(window_reports, "chronos_garch", "mae"),
        "rmse": _mean_metric(window_reports, "chronos_garch", "rmse"),
        "bias": _mean_metric(window_reports, "chronos_garch", "bias"),
    }
    coverage = float(np.mean([row["interval_coverage_90"] for row in window_reports]))
    monte_carlo_valid = bool(all(row["monte_carlo_valid"] for row in window_reports))

    report = {
        "generated_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "data_path": str(data_path),
        "horizon_days": args.horizon,
        "windows": len(window_reports),
        "monte_carlo_scenarios": args.monte_carlo_scenarios,
        "chronos_requested": settings.enable_chronos,
        "chronos_model_name": settings.chronos_model_name,
        "chronos_loaded": model.chronos_loaded,
        "chronos_pipeline": model.pipeline_kind,
        "garch_loaded": model.garch_fit is not None,
        "quality_label": _quality_label(
            model_mae=model_summary["mae"],
            best_baseline_mae=baseline_summary[best_baseline_name]["mae"],
            coverage=coverage,
            monte_carlo_valid=monte_carlo_valid,
        ),
        "summary": {
            "chronos_garch": model_summary,
            "baselines": baseline_summary,
            "best_baseline": {
                "name": best_baseline_name,
                **baseline_summary[best_baseline_name],
            },
            "interval_coverage_90": coverage,
            "monte_carlo_valid": monte_carlo_valid,
        },
        "windows_detail": window_reports,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backtest Chronos + GARCH + Monte Carlo forecast quality.")
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--output-path", default=None)
    parser.add_argument("--horizon", type=int, default=30)
    parser.add_argument("--windows", type=int, default=4)
    parser.add_argument("--min-train-days", type=int, default=365)
    parser.add_argument("--monte-carlo-scenarios", type=int, default=5000)
    parser.add_argument("--enable-chronos", action="store_true", help="Force ENABLE_CHRONOS=true for this run.")
    parser.add_argument("--disable-chronos", action="store_true", help="Force ENABLE_CHRONOS=false for a fallback-only run.")
    return parser.parse_args()


def main() -> None:
    report = run_backtest(parse_args())
    summary = report["summary"]
    print(f"Forecast backtest saved to {get_settings().forecast_backtest_report_path}")
    print(f"Quality: {report['quality_label']}")
    print(
        "Chronos+GARCH MAE={:.4f}, RMSE={:.4f}; best baseline={} MAE={:.4f}; coverage90={:.3f}; monte_carlo_valid={}".format(
            summary["chronos_garch"]["mae"],
            summary["chronos_garch"]["rmse"],
            summary["best_baseline"]["name"],
            summary["best_baseline"]["mae"],
            summary["interval_coverage_90"],
            summary["monte_carlo_valid"],
        )
    )


if __name__ == "__main__":
    main()
