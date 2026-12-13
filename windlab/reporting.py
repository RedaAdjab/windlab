"""Replay reporting policies and estimate their airtime and radio-energy trade-offs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from windlab.timeutils import parse_utc

AIRTIME_SECONDS = 0.066
DAILY_AIRTIME_BUDGET_SECONDS = 30.0
RADIO_CHARGE_MC = 4.34
MODELED_CYCLE_CHARGE_MC = 17.37
SUPPLY_VOLTS = 3.0


def _policy_indices(
    values: np.ndarray,
    policy: str,
    base_period_seconds: int,
    delta_threshold: float,
) -> np.ndarray:
    observed = np.flatnonzero(np.isfinite(values))
    if not len(observed):
        return observed
    sent = [int(observed[0])]
    if policy.startswith("fixed_"):
        period_minutes = int(policy.split("_")[1].removesuffix("min"))
        step = max(1, round(period_minutes * 60 / base_period_seconds))
        return observed[(observed - observed[0]) % step == 0]

    if policy == "send_on_delta":
        last_sent = float(values[sent[0]])
        for index in observed[1:]:
            if abs(values[index] - last_sent) >= delta_threshold:
                sent.append(int(index))
                last_sent = float(values[index])
        return np.asarray(sent, dtype=int)

    if policy == "shared_predictor":
        max_silence = max(1, round(30 * 60 / base_period_seconds))
        last = int(observed[0])
        previous: int | None = None
        for index in observed[1:]:
            if previous is None:
                prediction = values[last]
            else:
                slope = (values[last] - values[previous]) / (last - previous)
                prediction = values[last] + slope * (index - last)
            if abs(values[index] - prediction) >= delta_threshold or index - last >= max_silence:
                sent.append(int(index))
                previous, last = last, int(index)
        return np.asarray(sent, dtype=int)

    if policy == "variable_period":
        low_change_step = max(1, round(60 / base_period_seconds))
        calm_step = max(1, round(10 * 60 / base_period_seconds))
        last = int(observed[0])
        for index in observed[1:]:
            window_start = max(0, int(index) - round(10 * 60 / base_period_seconds))
            recent = values[window_start : int(index) + 1]
            recent = recent[np.isfinite(recent)]
            change_step = low_change_step if len(recent) >= 2 and np.std(recent) >= 0.8 else calm_step
            if index - last >= change_step:
                sent.append(int(index))
                last = int(index)
        return np.asarray(sent, dtype=int)

    raise ValueError(f"Unknown reporting policy: {policy}")


def simulate_reporting(
    frame: pd.DataFrame,
    base_period_seconds: int = 20,
    delta_threshold: float = 0.5,
) -> pd.DataFrame:
    """Compare fixed cadence, delta, shared linear predictor, and variable cadence.

    Sampling remains at the base cadence for every policy. Only reporting is
    suppressed; the reported energy estimate therefore counts radio savings
    only, not the energy of skipped sensor/MCU cycles.
    """
    if base_period_seconds <= 0 or delta_threshold <= 0:
        raise ValueError("base_period_seconds and delta_threshold must be positive")
    if "grid_time" in frame:
        timestamps = parse_utc(frame["grid_time"])
    elif "received_at" in frame:
        timestamps = parse_utc(frame["received_at"])
    else:
        raise ValueError("Input must contain grid_time or received_at")
    values = pd.to_numeric(frame["wind_speed"], errors="coerce").to_numpy(
        dtype=float, copy=True
    )
    if "grid_status" in frame:
        values[frame["grid_status"].ne("observed").to_numpy()] = np.nan
    duration_days = (
        ((timestamps.max() - timestamps.min()).total_seconds() + base_period_seconds) / 86400
        if timestamps.notna().sum() > 1 else 0
    )
    if duration_days <= 0:
        raise ValueError("At least two timestamped samples are required")

    policies = ("fixed_1min", "fixed_3min", "fixed_10min",
                "send_on_delta", "shared_predictor", "variable_period")
    results = []
    for policy in policies:
        sent = _policy_indices(values, policy, base_period_seconds, delta_threshold)
        reconstruction = np.full(len(values), np.nan)
        last_value = np.nan
        sent_set = set(sent.tolist())
        for index in range(len(values)):
            if index in sent_set:
                last_value = values[index]
            reconstruction[index] = last_value
        valid = np.isfinite(values) & np.isfinite(reconstruction)
        absolute_error = np.abs(values[valid] - reconstruction[valid])
        count_per_day = len(sent) / duration_days
        skipped_per_day = max(0.0, len(np.flatnonzero(np.isfinite(values))) / duration_days - count_per_day)
        airtime_per_day = count_per_day * AIRTIME_SECONDS
        radio_saving = skipped_per_day * RADIO_CHARGE_MC * SUPPLY_VOLTS / 1000
        results.append(
            {
                "policy": policy,
                "reported_frames_per_day": count_per_day,
                "airtime_seconds_per_day": airtime_per_day,
                "within_30s_day_budget": airtime_per_day <= DAILY_AIRTIME_BUDGET_SECONDS,
                "server_mae_m_s": float(np.mean(absolute_error)) if len(absolute_error) else np.nan,
                "server_rmse_m_s": float(np.sqrt(np.mean(absolute_error**2))) if len(absolute_error) else np.nan,
                "estimated_radio_energy_saved_mJ_day": radio_saving,
                "estimated_whole_cycle_saving_upper_bound_mJ_day": (
                    skipped_per_day * MODELED_CYCLE_CHARGE_MC * SUPPLY_VOLTS / 1000
                ),
                "radio_share_of_modeled_10s_cycle": RADIO_CHARGE_MC / MODELED_CYCLE_CHARGE_MC,
            }
        )
    return pd.DataFrame(results)


def save_reporting_results(results: pd.DataFrame, output_dir: str | Path) -> None:
    """Write the policy table and, when available, an error-versus-frame Pareto plot."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    results.to_csv(destination / "reporting_pareto.csv", index=False)
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    figure, axis = plt.subplots(figsize=(8, 5))
    points = axis.scatter(
        results["reported_frames_per_day"],
        results["server_mae_m_s"],
        c=results["estimated_radio_energy_saved_mJ_day"],
        cmap="viridis",
        s=65,
    )
    budget_frames = DAILY_AIRTIME_BUDGET_SECONDS / AIRTIME_SECONDS
    axis.axvline(budget_frames, color="firebrick", linestyle="--", label="30 s/day airtime budget")
    label_offsets = {
        "fixed_1min": (8, 8),
        "fixed_3min": (8, 8),
        "fixed_10min": (-58, 12),
        "send_on_delta": (8, 8),
        "shared_predictor": (-112, 8),
        "variable_period": (8, -18),
    }
    for row in results.itertuples(index=False):
        axis.annotate(
            row.policy.replace("_", " "),
            (row.reported_frames_per_day, row.server_mae_m_s),
            xytext=label_offsets.get(row.policy, (6, 6)),
            textcoords="offset points",
            fontsize=8,
        )
    axis.set(
        xlabel="Reported frames per day (fewer is better)",
        ylabel="Server reconstruction MAE (m/s; lower is better)",
        title="Adaptive reporting: accuracy, radio use, and fair-use budget",
    )
    axis.grid(alpha=0.25)
    axis.legend()
    figure.colorbar(points, ax=axis, label="Estimated radio energy saved (mJ/day)")
    figure.tight_layout()
    figure.savefig(destination / "reporting_pareto.png", dpi=160)
    plt.close(figure)
