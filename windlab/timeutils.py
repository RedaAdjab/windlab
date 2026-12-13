"""Timestamp parsing that makes timezone assumptions explicit."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd


def parse_utc(values: Iterable[object]) -> pd.Series:
    """Parse timezone-aware timestamps and reject naive local-time values."""
    series = pd.Series(values)
    for value in series.dropna():
        try:
            timestamp = pd.Timestamp(value)
        except (TypeError, ValueError):
            continue
        if pd.notna(timestamp) and timestamp.tzinfo is None:
            raise ValueError(
                "Timestamps must include a timezone (for example Z or +01:00); "
                "localize local-time data explicitly before analysis"
            )
    return pd.to_datetime(series, utc=True, errors="coerce")
