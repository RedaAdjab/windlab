"""Persistence and ridge baselines evaluated by chronological walk-forward splits."""

from __future__ import annotations

import numpy as np
import pandas as pd

from windlab.exploration import direction_components
from windlab.timeutils import parse_utc

BAD_FLAGS = {"failed_read", "out_of_range", "gust_below_speed", "possible_stuck"}


def _features(data: pd.DataFrame, timestamps: pd.Series) -> pd.DataFrame:
    feature_frame = pd.DataFrame(index=data.index)
    channels = {
        "wind_speed": data["wind_speed"],
        "u": data["u"],
        "v": data["v"],
    }
    for name, values in channels.items():
        feature_frame[f"{name}_now"] = values
        for lag in (1, 3, 9, 30, 90):
            feature_frame[f"{name}_lag_{lag}"] = values.shift(lag)
        feature_frame[f"{name}_mean_10min"] = values.rolling(30, min_periods=24).mean()
        feature_frame[f"{name}_std_10min"] = values.rolling(30, min_periods=24).std()
    hour = timestamps.dt.hour + timestamps.dt.minute / 60
    feature_frame["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    feature_frame["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    day = timestamps.dt.dayofyear
    feature_frame["day_sin"] = np.sin(2 * np.pi * day / 365.25)
    feature_frame["day_cos"] = np.cos(2 * np.pi * day / 365.25)
    return feature_frame


def _future_mean(values: np.ndarray, start_offset: int, window: int = 30) -> np.ndarray:
    cumulative = np.concatenate(([0.0], np.nancumsum(np.where(np.isfinite(values), values, 0.0))))
    counts = np.concatenate(([0], np.cumsum(np.isfinite(values))))
    starts = np.arange(len(values)) + start_offset
    stops = starts + window
    valid_bounds = stops <= len(values)
    output = np.full(len(values), np.nan)
    positions = np.flatnonzero(valid_bounds)
    sums = cumulative[stops[positions]] - cumulative[starts[positions]]
    valid_counts = counts[stops[positions]] - counts[starts[positions]]
    enough = valid_counts >= int(window * 0.8)
    output[positions[enough]] = sums[enough] / valid_counts[enough]
    return output


def _ridge_predict(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray) -> np.ndarray:
    mean = train_x.mean(axis=0)
    scale = train_x.std(axis=0)
    scale[scale == 0] = 1.0
    normalized_train = (train_x - mean) / scale
    normalized_test = (test_x - mean) / scale
    design_train = np.column_stack((np.ones(len(normalized_train)), normalized_train))
    design_test = np.column_stack((np.ones(len(normalized_test)), normalized_test))
    penalty = np.eye(design_train.shape[1]) * 1.0
    penalty[0, 0] = 0.0
    coefficients = np.linalg.solve(design_train.T @ design_train + penalty, design_train.T @ train_y)
    return design_test @ coefficients


def walk_forward_forecast(
    frame: pd.DataFrame,
    holdout_days: int = 3,
    base_period_seconds: int = 20,
) -> pd.DataFrame:
    """Forecast future 10-minute mean speed at 10/30/60-minute horizons.

    Each test day is predicted using only data whose target window ended before
    that day; features use current and trailing observations only.
    """
    if holdout_days < 1:
        raise ValueError("holdout_days must be at least one")
    if base_period_seconds != 20:
        raise ValueError("This benchmark currently expects the report's 20-second cadence")
    if "grid_time" in frame:
        timestamps = parse_utc(frame["grid_time"])
    elif "received_at" in frame:
        timestamps = parse_utc(frame["received_at"])
    else:
        raise ValueError("Input must contain grid_time or received_at")
    data = frame.copy().reset_index(drop=True)
    data["_time"] = timestamps.reset_index(drop=True)
    data["wind_speed"] = pd.to_numeric(data["wind_speed"], errors="coerce")
    data["wind_direction"] = pd.to_numeric(data["wind_direction"], errors="coerce")
    if "grid_status" in data:
        data.loc[data["grid_status"].ne("observed"), "wind_speed"] = np.nan
    if "quality_flags" in data:
        flagged = data["quality_flags"].fillna("").map(
            lambda flags: bool(BAD_FLAGS.intersection(filter(None, str(flags).split(";"))))
        )
        data.loc[flagged, "wind_speed"] = np.nan
        data.loc[flagged, "wind_direction"] = np.nan
    data["u"], data["v"] = direction_components(data["wind_speed"], data["wind_direction"])
    keep = data["_time"].notna()
    data, timestamps = data.loc[keep].reset_index(drop=True), data.loc[keep, "_time"].reset_index(drop=True)
    if len(data) < 120:
        raise ValueError("At least 40 minutes of timestamped data are required")
    values = data["wind_speed"].to_numpy(dtype=float)
    feature_frame = _features(data, timestamps)
    horizons = (10, 30, 60)
    rows: list[dict[str, object]] = []
    start = timestamps.max() - pd.Timedelta(days=holdout_days)
    forecast_issue = np.arange(len(data)) % 30 == 0

    target_channels = {"wind_speed": values, "u": data["u"].to_numpy(), "v": data["v"].to_numpy()}
    for horizon_minutes in horizons:
        offset = int(horizon_minutes * 60 / base_period_seconds)
        target_end = timestamps + pd.to_timedelta(offset + 29, unit="s") * base_period_seconds
        day_starts = pd.date_range(start.normalize(), timestamps.max().normalize(), freq="D")
        for target_name, target_values in target_channels.items():
            target = _future_mean(target_values, offset)
            eligible = (
                feature_frame.notna().all(axis=1).to_numpy()
                & np.isfinite(target)
                & timestamps.notna().to_numpy()
                & forecast_issue
            )
            holdout_mask = eligible & (timestamps >= start).to_numpy()
            if not holdout_mask.any():
                continue
            for day_start in day_starts:
                test_mask = holdout_mask & (timestamps >= day_start).to_numpy() & (
                    timestamps < day_start + pd.Timedelta(days=1)
                ).to_numpy()
                train_mask = eligible & (timestamps < day_start).to_numpy() & (
                    target_end < day_start
                ).to_numpy()
                if not test_mask.any() or train_mask.sum() < 30:
                    continue
                x_train = feature_frame.loc[train_mask].to_numpy(dtype=float)
                y_train = target[train_mask]
                x_test = feature_frame.loc[test_mask].to_numpy(dtype=float)
                ridge = _ridge_predict(x_train, y_train, x_test)
                test_indexes = np.flatnonzero(test_mask)
                persistence_feature = f"{target_name}_mean_10min"
                for index, prediction in zip(test_indexes, ridge):
                    persistence = float(feature_frame.loc[index, persistence_feature])
                    rows.extend(
                        [
                            {
                                "issue_time": timestamps.iloc[index],
                                "target": target_name,
                                "horizon_minutes": horizon_minutes,
                                "model": "persistence",
                                "observed_10min_mean": target[index],
                                "predicted_10min_mean": persistence,
                            },
                            {
                                "issue_time": timestamps.iloc[index],
                                "target": target_name,
                                "horizon_minutes": horizon_minutes,
                                "model": "ridge",
                                "observed_10min_mean": target[index],
                                "predicted_10min_mean": float(prediction),
                            },
                        ]
                    )
    if not rows:
        raise ValueError(
            "Not enough pre-holdout training data; collect more than the requested holdout period"
        )
    return pd.DataFrame(rows)


def summarize_forecast(predictions: pd.DataFrame) -> pd.DataFrame:
    """Compute MAE, RMSE, and skill against persistence from prediction rows."""
    errors = predictions.assign(
        absolute_error=lambda result: (
            result["predicted_10min_mean"] - result["observed_10min_mean"]
        ).abs(),
        squared_error=lambda result: (
            result["predicted_10min_mean"] - result["observed_10min_mean"]
        ) ** 2,
    )
    baseline_errors = errors.loc[errors["model"].eq("persistence")].groupby(
        ["horizon_minutes", "target"]
    )["absolute_error"].mean()
    metrics = errors.groupby(["horizon_minutes", "target", "model"], as_index=False).agg(
        mae=("absolute_error", "mean"),
        mse=("squared_error", "mean"),
        samples=("absolute_error", "size"),
    )
    metrics["rmse"] = np.sqrt(metrics.pop("mse"))
    metrics["skill_vs_persistence"] = metrics.apply(
        lambda row: 1 - row["mae"] / baseline_errors.loc[
            (row["horizon_minutes"], row["target"])
        ]
        if baseline_errors.loc[(row["horizon_minutes"], row["target"])] > 0 else np.nan,
        axis=1,
    )
    return metrics
