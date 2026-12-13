"""Exploratory wind statistics that respect circular direction data."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from windlab.timeutils import parse_utc

def direction_components(speed: pd.Series, direction_degrees: pd.Series) -> tuple[pd.Series, pd.Series]:
    radians = np.deg2rad(direction_degrees.astype(float))
    return -speed * np.sin(radians), -speed * np.cos(radians)


def circular_mean_degrees(direction: pd.Series) -> float:
    values = np.deg2rad(direction.dropna().to_numpy(dtype=float))
    if len(values) == 0:
        return float("nan")
    mean_angle = math.atan2(np.sin(values).mean(), np.cos(values).mean())
    return float(np.rad2deg(mean_angle) % 360.0)


def _weibull_fit(speed: pd.Series) -> tuple[float, float]:
    values = speed.dropna().to_numpy(dtype=float)
    values = values[values > 0]
    if len(values) < 2:
        return float("nan"), float("nan")
    coefficient = values.std(ddof=0) / values.mean()
    target = 1.0 + coefficient**2

    def ratio(shape: float) -> float:
        return math.gamma(1 + 2 / shape) / math.gamma(1 + 1 / shape) ** 2

    low, high = 0.2, 20.0
    for _ in range(80):
        middle = (low + high) / 2
        if ratio(middle) > target:
            low = middle
        else:
            high = middle
    shape = (low + high) / 2
    scale = float(values.mean() / math.gamma(1 + 1 / shape))
    return shape, scale


def build_exploration_tables(
    frame: pd.DataFrame,
    timestamp_column: str = "grid_time",
) -> dict[str, pd.DataFrame]:
    data = frame.copy()
    time_column = timestamp_column if timestamp_column in data.columns else "received_at"
    data[time_column] = parse_utc(data[time_column])
    data = data.loc[data[time_column].notna()].sort_values(time_column)
    speed = pd.to_numeric(data["wind_speed"], errors="coerce")
    direction = pd.to_numeric(data["wind_direction"], errors="coerce")
    data = data.assign(wind_speed=speed, wind_direction=direction)
    data["hour_utc"] = data[time_column].dt.hour
    diurnal = data.groupby("hour_utc", as_index=False).agg(
        mean_speed=("wind_speed", "mean"),
        median_speed=("wind_speed", "median"),
        sample_count=("wind_speed", "count"),
    )

    bins = np.arange(0, 361, 22.5)
    directions = pd.cut(data["wind_direction"] % 360, bins=bins, right=False, include_lowest=True)
    rose = data.assign(direction_bin=directions).groupby(
        "direction_bin", observed=False, as_index=False
    ).agg(count=("wind_direction", "count"), mean_speed=("wind_speed", "mean"))

    u, v = direction_components(data["wind_speed"], data["wind_direction"])
    data["u"], data["v"] = u, v
    time_indexed = data.set_index(time_column)
    ten_minute = time_indexed[["wind_speed", "u", "v"]].resample("10min").agg(
        {"wind_speed": ["mean", "std"], "u": "mean", "v": "mean"}
    )
    ten_minute.columns = ["_".join(column) for column in ten_minute.columns]
    ten_minute["turbulence_intensity"] = (
        ten_minute["wind_speed_std"] / ten_minute["wind_speed_mean"].replace(0, np.nan)
    )
    ten_minute["vector_direction"] = (
        np.rad2deg(np.arctan2(-ten_minute["u_mean"], -ten_minute["v_mean"])) % 360
    )

    speed_series = time_indexed["wind_speed"].dropna()
    autocorrelation = pd.DataFrame(
        [
            {"lag_slots": lag, "lag_seconds": lag * 20,
             "autocorrelation": speed_series.autocorr(lag=lag)}
            for lag in range(1, min(91, max(2, len(speed_series) // 2)))
        ]
    )
    shape, scale = _weibull_fit(data["wind_speed"])
    summary = pd.DataFrame(
        [
            {"metric": "records", "value": int(data["wind_speed"].count())},
            {"metric": "mean_speed_m_s", "value": float(data["wind_speed"].mean())},
            {"metric": "median_speed_m_s", "value": float(data["wind_speed"].median())},
            {"metric": "mean_direction_deg_circular", "value": circular_mean_degrees(data["wind_direction"])},
            {"metric": "weibull_shape_k", "value": shape},
            {"metric": "weibull_scale_c_m_s", "value": scale},
        ]
    )
    return {
        "summary": summary,
        "diurnal": diurnal,
        "wind_rose": rose,
        "ten_minute": ten_minute.reset_index(names="time"),
        "autocorrelation": autocorrelation,
    }


def save_exploration_tables(tables: dict[str, pd.DataFrame], output_dir: str | Path) -> None:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(destination / f"{name}.csv", index=False)

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    diurnal = tables["diurnal"]
    figure, axis = plt.subplots(figsize=(8, 4))
    axis.plot(diurnal["hour_utc"], diurnal["mean_speed"], marker="o")
    axis.set(xlabel="Hour (UTC)", ylabel="Mean wind speed (m/s)", title="Diurnal wind-speed cycle")
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(destination / "diurnal.png", dpi=150)
    plt.close(figure)
