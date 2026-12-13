"""Align external reference time series without silently shifting time zones."""

from __future__ import annotations

import pandas as pd

from windlab.timeutils import parse_utc

def compare_reference(
    sensor: pd.DataFrame,
    reference: pd.DataFrame,
    sensor_time: str = "grid_time",
    reference_time: str = "timestamp",
    tolerance: str = "10min",
) -> pd.DataFrame:
    """Nearest-time merge of sensor and reference CSV data using UTC timestamps."""
    for name, frame, column in (
        ("sensor", sensor, sensor_time),
        ("reference", reference, reference_time),
    ):
        if column not in frame:
            raise ValueError(f"{name} data is missing time column {column!r}")
    left = sensor.copy()
    right = reference.copy()
    left["_time_utc"] = parse_utc(left[sensor_time])
    right["_time_utc"] = parse_utc(right[reference_time])
    left = left.dropna(subset=["_time_utc"]).sort_values("_time_utc")
    right = right.dropna(subset=["_time_utc"]).sort_values("_time_utc")
    merged = pd.merge_asof(
        left,
        right,
        on="_time_utc",
        direction="nearest",
        tolerance=pd.Timedelta(tolerance),
        suffixes=("_sensor", "_reference"),
    )
    for field in ("temperature", "wind_speed"):
        sensor_field, reference_field = f"{field}_sensor", f"{field}_reference"
        if sensor_field in merged and reference_field in merged:
            merged[f"{field}_sensor_minus_reference"] = (
                pd.to_numeric(merged[sensor_field], errors="coerce")
                - pd.to_numeric(merged[reference_field], errors="coerce")
            )
    return merged.drop(columns="_time_utc")
