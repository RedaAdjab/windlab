"""Rule and robust-residual anomaly baselines with synthetic-fault evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from windlab.qc import classify_records

def robust_speed_flags(speed: pd.Series, window: int = 31, threshold: float = 6.0) -> pd.Series:
    """Flag large deviations from a trailing rolling median and MAD."""
    values = pd.to_numeric(speed, errors="coerce")
    median = values.rolling(window, center=False, min_periods=max(5, window // 3)).median()
    residual = values - median
    mad = residual.abs().rolling(window, center=False, min_periods=max(5, window // 3)).median()
    score = residual.abs() / (1.4826 * mad.replace(0, np.nan))
    return score.gt(threshold).fillna(False)


def inject_synthetic_faults(
    frame: pd.DataFrame,
    seed: int = 31,
) -> tuple[pd.DataFrame, pd.Series]:
    """Inject labelled spike, stuck, drift, and direction-rotation segments."""
    if len(frame) < 40:
        raise ValueError("At least 40 rows are required for synthetic fault injection")
    data = frame.copy()
    labels = pd.Series(False, index=data.index, name="synthetic_fault")
    speed = pd.to_numeric(data["wind_speed"], errors="coerce").copy()
    count = len(data)

    spike_index = count // 5
    speed.iloc[spike_index] = float(speed.median() + max(12.0, speed.std() * 8))
    labels.iloc[spike_index] = True

    stuck_start = count * 2 // 5
    stuck_stop = min(stuck_start + max(5, count // 50), count)
    speed.iloc[stuck_start:stuck_stop] = speed.iloc[stuck_start - 1]
    labels.iloc[stuck_start:stuck_stop] = True

    drift_start = count * 3 // 5
    drift_stop = min(drift_start + max(5, count // 30), count)
    speed.iloc[drift_start:drift_stop] += np.linspace(0, 10, drift_stop - drift_start)
    labels.iloc[drift_start:drift_stop] = True
    data["wind_speed"] = speed

    direction = pd.to_numeric(data["wind_direction"], errors="coerce").copy()
    rotation_start = count * 4 // 5
    direction.iloc[rotation_start:] = (direction.iloc[rotation_start:] + 180) % 360
    data["wind_direction"] = direction
    labels.iloc[rotation_start:] = True
    return data, labels


def anomaly_benchmark(frame: pd.DataFrame, seed: int = 31) -> pd.DataFrame:
    corrupted, truth = inject_synthetic_faults(frame, seed=seed)
    rule_flags = classify_records(
        corrupted,
        stuck_slots=max(5, len(corrupted) // 100),
    )["quality_flags"].fillna("")
    rule_predictions = rule_flags.str.contains(
        "possible_spike|possible_stuck|out_of_range|gust_below_speed", regex=True
    )
    predictions: dict[str, pd.Series] = {
        "rule_baseline": rule_predictions,
        "robust_residual": robust_speed_flags(corrupted["wind_speed"]),
    }
    try:
        from sklearn.ensemble import IsolationForest
    except ImportError:
        pass
    else:
        features = corrupted[["wind_speed", "wind_direction", "gust", "temperature"]].apply(
            pd.to_numeric, errors="coerce"
        )
        features = features.interpolate(limit_area="inside").ffill().bfill()
        model = IsolationForest(contamination=0.02, random_state=seed)
        predictions["isolation_forest"] = pd.Series(model.fit_predict(features) < 0, index=frame.index)
    rows = []
    for name, predicted in predictions.items():
        predicted = predicted.reindex(truth.index, fill_value=False).astype(bool)
        tp = int((predicted & truth).sum())
        fp = int((predicted & ~truth).sum())
        fn = int((~predicted & truth).sum())
        rows.append(
            {
                "method": name,
                "precision": tp / (tp + fp) if tp + fp else float("nan"),
                "recall": tp / (tp + fn) if tp + fn else float("nan"),
                "synthetic_fault_points": int(truth.sum()),
                "note": "Synthetic faults are easier than unlabelled field faults.",
            }
        )
    return pd.DataFrame(rows)
