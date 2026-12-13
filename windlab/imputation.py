"""Artificial-gap benchmarks for scalar measurements and circular direction."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _local_level_smoother(values: np.ndarray) -> np.ndarray:
    observed = np.isfinite(values)
    differences = np.diff(values[observed])
    observation_variance = float(np.nanvar(differences) / 2) if len(differences) else 1.0
    observation_variance = max(observation_variance, 1e-6)
    process_variance = max(observation_variance * 0.05, 1e-6)
    estimate = np.zeros(len(values), dtype=float)
    variance = np.zeros(len(values), dtype=float)
    first = np.flatnonzero(observed)
    if len(first) == 0:
        return np.full(len(values), np.nan)
    estimate[0] = values[first[0]]
    variance[0] = observation_variance
    for index in range(1, len(values)):
        predicted_variance = variance[index - 1] + process_variance
        if observed[index]:
            gain = predicted_variance / (predicted_variance + observation_variance)
            estimate[index] = estimate[index - 1] + gain * (values[index] - estimate[index - 1])
            variance[index] = (1 - gain) * predicted_variance
        else:
            estimate[index] = estimate[index - 1]
            variance[index] = predicted_variance
    smooth = estimate.copy()
    for index in range(len(values) - 2, -1, -1):
        predicted_variance = variance[index] + process_variance
        gain = variance[index] / predicted_variance
        smooth[index] += gain * (smooth[index + 1] - estimate[index])
    return smooth


def _boost_predictions(corrupted: np.ndarray, gap_indices: np.ndarray) -> np.ndarray | None:
    try:
        from sklearn.ensemble import HistGradientBoostingRegressor
    except ImportError:
        return None

    values = pd.Series(corrupted)
    features = pd.DataFrame(
        {f"offset_{offset}": values.shift(offset) for offset in range(-5, 6) if offset != 0}
    )
    valid_training = np.isfinite(corrupted) & ~features.isna().any(axis=1).to_numpy()
    valid_training[gap_indices] = False
    if valid_training.sum() < 20:
        return None
    model = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15, random_state=0)
    model.fit(features.loc[valid_training], corrupted[valid_training])
    return model.predict(features.iloc[gap_indices])


def benchmark_imputation(
    frame: pd.DataFrame,
    field: str = "wind_speed",
    gap_lengths: tuple[int, ...] = (1, 3, 10, 30),
    repetitions: int = 20,
    seed: int = 17,
) -> pd.DataFrame:
    """Mask reproducible interior gaps and score each reconstruction against truth."""
    if field not in frame:
        raise ValueError(f"Missing field: {field}")
    if repetitions < 1 or any(length < 1 for length in gap_lengths):
        raise ValueError("repetitions and gap lengths must be positive")
    original = pd.to_numeric(frame[field], errors="coerce").to_numpy(dtype=float)
    circular = field == "wind_direction"
    if circular:
        if "wind_speed" not in frame:
            raise ValueError("Direction imputation requires wind_speed for vector components")
        speed = pd.to_numeric(frame["wind_speed"], errors="coerce").to_numpy(dtype=float)
        radians = np.deg2rad(original)
        component_truth = [-speed * np.sin(radians), -speed * np.cos(radians)]
        valid = np.isfinite(original) & np.isfinite(speed) & (speed > 0)
    else:
        component_truth = [original]
        valid = np.isfinite(original)
    rng = np.random.default_rng(seed)
    results: list[dict[str, object]] = []

    for gap_length in gap_lengths:
        possible = np.array(
            [
                start for start in range(5, len(original) - gap_length - 5)
                if valid[start : start + gap_length].all()
                and valid[start - 5 : start].all()
                and valid[start + gap_length : start + gap_length + 5].all()
            ],
            dtype=int,
        )
        if not len(possible):
            continue
        selected = rng.choice(possible, size=min(repetitions, len(possible)), replace=False)
        for start in selected:
            indices = np.arange(start, start + gap_length)
            component_predictions: dict[str, list[np.ndarray]] = {
                "linear": [],
                "forward_fill": [],
                "kalman_local_level": [],
            }
            boost_available = True
            for component in component_truth:
                corrupted = component.copy()
                corrupted[indices] = np.nan
                component_predictions["linear"].append(
                    pd.Series(corrupted).interpolate(limit_area="inside").to_numpy()[indices]
                )
                component_predictions["forward_fill"].append(
                    pd.Series(corrupted).ffill().to_numpy()[indices]
                )
                component_predictions["kalman_local_level"].append(
                    _local_level_smoother(corrupted)[indices]
                )
                boosted = _boost_predictions(corrupted, indices)
                if boosted is None:
                    boost_available = False
                else:
                    component_predictions.setdefault("gradient_boosting", []).append(boosted)
            if not boost_available:
                component_predictions.pop("gradient_boosting", None)
            for method, predicted_components in component_predictions.items():
                if circular:
                    predicted = np.rad2deg(
                        np.arctan2(-predicted_components[0], -predicted_components[1])
                    ) % 360
                    error = (predicted - original[indices] + 180) % 360 - 180
                    unit = "degrees"
                else:
                    error = predicted_components[0] - original[indices]
                    unit = "field_units"
                results.append(
                    {
                        "field": field,
                        "gap_slots": gap_length,
                        "method": method,
                        "mae": float(np.mean(np.abs(error))),
                        "rmse": float(np.sqrt(np.mean(error**2))),
                        "error_unit": unit,
                        "samples": len(error),
                    }
                )
    if not results:
        raise ValueError("Not enough clean, contiguous data to place the requested artificial gaps")
    return pd.DataFrame(results).groupby(
        ["field", "gap_slots", "method"], as_index=False
    ).agg(
        mae=("mae", "mean"),
        rmse=("rmse", "mean"),
        error_unit=("error_unit", "first"),
        samples=("samples", "sum"),
    )
