"""Non-destructive quality flags and frame-counter-based regularization."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from windlab.timeutils import parse_utc

NUMERIC_FIELDS = ("wind_speed", "wind_direction", "gust", "temperature")
DEFAULT_PERIOD_SECONDS = 20
COUNTER_REORDER_TOLERANCE = 64


def _flags_for_row(row: pd.Series) -> list[str]:
    values = [row.get(field, np.nan) for field in NUMERIC_FIELDS]
    flags: list[str] = []
    numeric = [pd.to_numeric(value, errors="coerce") for value in values]
    speed, direction, gust, temperature = numeric

    if all(pd.notna(value) for value in numeric) and all(value == 0 for value in numeric):
        flags.append("failed_read")
    elif pd.notna(temperature) and temperature == 0:
        flags.append("failed_read")
    elif (
        pd.notna(speed) and speed == 0 and pd.notna(gust) and gust == 0
        and pd.notna(direction) and direction == 0 and pd.notna(temperature)
    ):
        flags.append("ambiguous_calm")

    limits = {
        "wind_speed": (0.0, 75.0),
        "wind_direction": (0.0, 360.0),
        "gust": (0.0, 100.0),
        "temperature": (-50.0, 80.0),
    }
    for field, (low, high) in limits.items():
        value = pd.to_numeric(row.get(field), errors="coerce")
        if pd.notna(value) and not low <= value <= high:
            flags.append("out_of_range")
            break
    if pd.notna(speed) and pd.notna(gust) and gust < speed:
        flags.append("gust_below_speed")
    return flags


def classify_records(
    records: pd.DataFrame,
    stuck_slots: int = 180,
    spike_window: int = 7,
) -> pd.DataFrame:
    """Return records with quality flags; retain every input row and value."""
    if stuck_slots < 2:
        raise ValueError("stuck_slots must be at least 2")
    if spike_window < 3 or spike_window % 2 == 0:
        raise ValueError("spike_window must be an odd number of at least 3")

    frame = records.copy()
    frame["received_at"] = parse_utc(frame.get("received_at", pd.Series(dtype=object)))
    for field in NUMERIC_FIELDS:
        frame[field] = pd.to_numeric(frame.get(field), errors="coerce")
    frame["f_cnt"] = pd.to_numeric(frame.get("f_cnt"), errors="coerce")
    frame["quality_flags"] = frame.apply(
        lambda row: ";".join(_flags_for_row(row)), axis=1
    )

    ordered = frame.sort_values(["received_at", "f_cnt"], kind="stable")
    speed = ordered["wind_speed"]
    median = speed.rolling(spike_window, center=True, min_periods=3).median()
    deviation = (speed - median).abs()
    mad = (speed - median).abs().rolling(spike_window, center=True, min_periods=3).median()
    spike = deviation > np.maximum(6.0 * 1.4826 * mad.fillna(0.0), 5.0)
    spike_index = ordered.index[spike.fillna(False)]
    frame.loc[spike_index, "quality_flags"] = frame.loc[spike_index, "quality_flags"].map(
        lambda value: _append_flag(value, "possible_spike")
    )

    same = ordered["wind_speed"].eq(ordered["wind_speed"].shift())
    run_id = (~same).cumsum()
    run_lengths = ordered.groupby(run_id)["wind_speed"].transform("size")
    stuck_index = ordered.index[
        (run_lengths >= stuck_slots) & ordered["wind_speed"].notna()
    ]
    frame.loc[stuck_index, "quality_flags"] = frame.loc[stuck_index, "quality_flags"].map(
        lambda value: _append_flag(value, "possible_stuck")
    )
    return frame


def _append_flag(flags: str, flag: str) -> str:
    existing = [value for value in flags.split(";") if value]
    if flag not in existing:
        existing.append(flag)
    return ";".join(existing)


def _session_ids(
    ordered: pd.DataFrame,
    period_seconds: int,
    reorder_tolerance: int,
) -> pd.Series:
    counters = ordered["f_cnt"].to_numpy(dtype=float)
    timestamps = ordered["received_at"]
    sessions = np.zeros(len(ordered), dtype=int)
    session = 0
    high_water: float | None = None
    previous_time: pd.Timestamp | None = None
    for index, counter in enumerate(counters):
        timestamp = timestamps.iloc[index]
        if not np.isfinite(counter):
            if index:
                session += 1
            high_water = None
        elif high_water is not None and counter < high_water:
            elapsed = (
                (timestamp - previous_time).total_seconds()
                if pd.notna(timestamp) and previous_time is not None and pd.notna(previous_time)
                else 0
            )
            if high_water - counter > reorder_tolerance or elapsed >= 2 * period_seconds:
                session += 1
                high_water = counter
        else:
            high_water = counter
        sessions[index] = session
        if pd.notna(timestamp):
            previous_time = timestamp
    return pd.Series(sessions, index=ordered.index, dtype="int64")


def build_master_grid(
    records: pd.DataFrame,
    period_seconds: int = DEFAULT_PERIOD_SECONDS,
    reorder_tolerance: int = COUNTER_REORDER_TOLERANCE,
) -> pd.DataFrame:
    """Sort within inferred counter epochs and insert explicit missing-counter slots.

    A counter decrease is considered a new epoch when it is large or follows a
    gap of at least two nominal periods. Short, sub-period reversals are treated
    as delayed/out-of-order frames and sorted by counter within the epoch.
    """
    if period_seconds <= 0:
        raise ValueError("period_seconds must be positive")
    if records["f_cnt"].isna().any():
        raise ValueError("Frame-counter gridding requires f_cnt on every record")
    frame = records.copy()
    frame["received_at"] = parse_utc(frame["received_at"])
    frame["f_cnt"] = pd.to_numeric(frame["f_cnt"], errors="coerce")
    if frame["f_cnt"].isna().any():
        raise ValueError("Frame counter contains a non-numeric value")
    if not np.equal(frame["f_cnt"], np.floor(frame["f_cnt"])).all():
        raise ValueError("Frame counter values must be integers")

    arrival_order = frame.sort_values(["received_at"], kind="stable")
    arrival_order["_session"] = _session_ids(
        arrival_order, period_seconds, reorder_tolerance
    ).to_numpy()
    arrival_order["_counter_reset"] = arrival_order["_session"].ne(
        arrival_order["_session"].shift(fill_value=arrival_order["_session"].iloc[0])
    )
    output: list[pd.DataFrame] = []
    for session, group in arrival_order.groupby("_session", sort=True):
        group = group.sort_values(["f_cnt", "received_at"], kind="stable")
        group["_duplicate_counter"] = group["f_cnt"].duplicated(keep="first")
        unique = group.loc[~group["_duplicate_counter"]].copy()
        if unique.empty:
            continue
        counters = unique["f_cnt"].astype("int64")
        start_counter = int(counters.min())
        end_counter = int(counters.max())
        grid = pd.DataFrame({"f_cnt": np.arange(start_counter, end_counter + 1)})
        grid = grid.merge(unique.drop(columns=["_session", "_duplicate_counter"]),
                          on="f_cnt", how="left", suffixes=("", "_record"))
        start_time = unique["received_at"].iloc[0]
        if pd.notna(start_time):
            grid["grid_time"] = start_time + pd.to_timedelta(
                (grid["f_cnt"] - start_counter) * period_seconds, unit="s"
            )
        else:
            grid["grid_time"] = pd.NaT
        grid["session_id"] = int(session)
        grid["grid_status"] = np.where(grid["received_at"].notna(), "observed", "lost_frame")
        grid["quality_flags"] = grid.get("quality_flags", pd.Series("", index=grid.index)).fillna("")
        if session > 0 and not grid.empty:
            first_index = grid.index[grid["received_at"].notna()][0]
            grid.loc[first_index, "quality_flags"] = _append_flag(
                grid.loc[first_index, "quality_flags"], "counter_reset"
            )
        grid.loc[grid["grid_status"].eq("lost_frame"), "quality_flags"] = "lost_frame"
        # A retained row can have independently detected QC flags; do not overwrite them.
        output.append(grid)

        duplicates = group.loc[group["_duplicate_counter"]].copy()
        if not duplicates.empty:
            duplicates["session_id"] = int(session)
            duplicates["grid_status"] = "duplicate_counter"
            duplicates["quality_flags"] = duplicates["quality_flags"].map(
                lambda value: _append_flag(str(value), "duplicate_counter")
            )
            duplicates["grid_time"] = duplicates["received_at"]
            output.append(duplicates)
    if not output:
        return pd.DataFrame(columns=[*records.columns, "grid_time", "session_id", "grid_status"])
    result = pd.concat(output, ignore_index=True, sort=False)
    return result.sort_values(["session_id", "f_cnt", "grid_status"], kind="stable").reset_index(drop=True)


def quality_summary(records: pd.DataFrame, grid: pd.DataFrame) -> pd.DataFrame:
    """Count overlapping record-level flags and missing/duplicate grid slots."""
    counts: dict[str, int] = {}
    for flags in records.get("quality_flags", pd.Series(dtype=str)).fillna(""):
        for flag in filter(None, str(flags).split(";")):
            counts[flag] = counts.get(flag, 0) + 1
    for status in ("lost_frame", "duplicate_counter"):
        counts[status] = int(grid.get("grid_status", pd.Series(dtype=str)).eq(status).sum())
    counts["counter_reset"] = int(
        grid.get("quality_flags", pd.Series(dtype=str)).fillna("").str.contains(
            r"(?:^|;)counter_reset(?:;|$)", regex=True
        ).sum()
    )
    return pd.DataFrame(
        [{"category": category, "count": count} for category, count in sorted(counts.items())]
    )


def valid_speed_mask(records: pd.DataFrame) -> Iterable[bool]:
    """Rows suitable for modeling, excluding only explicitly invalid QC categories."""
    excluded = {"failed_read", "out_of_range", "gust_below_speed", "possible_stuck"}
    return records["quality_flags"].fillna("").map(
        lambda flags: not excluded.intersection(filter(None, str(flags).split(";")))
    ) & records["wind_speed"].notna()
