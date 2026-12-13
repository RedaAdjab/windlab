import json

import numpy as np
import pandas as pd
import pytest

from windlab.exploration import circular_mean_degrees
from windlab.forecasting import summarize_forecast, walk_forward_forecast
from windlab.imputation import benchmark_imputation
from windlab.io import load_records
from windlab.qc import build_master_grid, classify_records, quality_summary
from windlab.reference import compare_reference
from windlab.reporting import simulate_reporting


def _record(timestamp: str, counter: int, speed: float = 1.0, temperature: float = 20.0) -> dict:
    return {
        "received_at": timestamp,
        "device_id": "test-node",
        "f_cnt": counter,
        "wind_speed": speed,
        "wind_direction": 90.0,
        "gust": max(speed, 1.2),
        "temperature": temperature,
    }


def test_loads_ttn_uplink_jsonl(tmp_path):
    source = tmp_path / "uplinks.jsonl"
    message = {
        "received_at": "2026-09-01T00:00:00Z",
        "end_device_ids": {"device_id": "node-a"},
        "uplink_message": {
            "f_cnt": 9,
            "decoded_payload": {
                "wind_speed": 1.2,
                "wind_direction": 12,
                "gust": 2.0,
                "temperature": 17,
            },
            "rx_metadata": [
                {"gateway_ids": {"gateway_id": "gw-a"}, "rssi": -100, "snr": 5}
            ],
            "settings": {"data_rate": {"lora": {"spreading_factor": 7, "bandwidth": 125000}}},
        },
    }
    source.write_text(json.dumps(message) + "\n", encoding="utf-8")
    row = load_records(source).iloc[0]
    assert row["device_id"] == "node-a"
    assert row["f_cnt"] == 9
    assert row["wind_speed"] == 1.2
    assert row["gateway_id"] == "gw-a"
    assert row["data_rate"] == "SF7BW125"


def test_frame_counter_grid_handles_gap_delay_duplicate_and_reset():
    rows = [
        _record("2026-09-01T00:00:00Z", 10),
        _record("2026-09-01T00:00:20Z", 12),
        _record("2026-09-01T00:00:21Z", 11),
        _record("2026-09-01T00:00:22Z", 12),
        _record("2026-09-01T00:03:00Z", 0),
    ]
    classified = classify_records(pd.DataFrame(rows))
    grid = build_master_grid(classified)
    assert ((grid["grid_status"] == "lost_frame") & (grid["f_cnt"] == 13)).sum() == 0
    assert (grid["grid_status"] == "lost_frame").sum() == 0
    assert (grid["grid_status"] == "duplicate_counter").sum() == 1
    reset_row = grid.loc[grid["f_cnt"].eq(0) & grid["grid_status"].eq("observed")].iloc[0]
    assert reset_row["session_id"] == 1
    assert "counter_reset" in reset_row["quality_flags"]

    missing = build_master_grid(classified.iloc[:2])
    assert missing["grid_status"].tolist() == ["observed", "lost_frame", "observed"]
    assert missing["f_cnt"].tolist() == [10, 11, 12]


def test_qc_distinguishes_failed_and_ambiguous_zero_rows():
    rows = [
        _record("2026-09-01T00:00:00Z", 1, 0, 0),
        _record("2026-09-01T00:00:20Z", 2, 0, 20),
        _record("2026-09-01T00:00:40Z", 3, 2, 20),
    ]
    rows[1]["gust"] = 0
    rows[1]["wind_direction"] = 0
    rows[-1]["gust"] = 1
    classified = classify_records(pd.DataFrame(rows))
    flags = classified["quality_flags"].tolist()
    assert "failed_read" in flags[0]
    assert "ambiguous_calm" in flags[1]
    assert "gust_below_speed" in flags[2]
    summary = quality_summary(classified, build_master_grid(classified))
    assert summary.set_index("category").loc["failed_read", "count"] == 1


def test_direction_mean_uses_circular_geometry():
    mean = circular_mean_degrees(pd.Series([359.0, 1.0]))
    assert min(mean, 360 - mean) < 1e-8


def test_imputation_benchmark_scores_circular_direction():
    times = pd.date_range("2026-09-01", periods=100, freq="20s", tz="UTC")
    frame = pd.DataFrame(
        {
            "wind_speed": np.full(100, 2.0),
            "wind_direction": (np.arange(100) * 2 + 350) % 360,
        },
        index=times,
    )
    result = benchmark_imputation(frame, field="wind_direction", gap_lengths=(3,), repetitions=2)
    assert set(result["error_unit"]) == {"degrees"}
    assert set(result["method"]).issuperset({"linear", "forward_fill", "kalman_local_level"})


def test_forecast_runs_chronological_speed_and_vector_targets():
    count = 5 * 24 * 180
    times = pd.date_range("2026-09-01", periods=count, freq="20s", tz="UTC")
    hour = np.arange(count) % 4320 / 180
    speed = 2.5 + 0.7 * np.sin(2 * np.pi * hour / 24)
    direction = (180 + 20 * np.sin(2 * np.pi * hour / 24)) % 360
    frame = pd.DataFrame(
        {
            "grid_time": times,
            "grid_status": "observed",
            "quality_flags": "",
            "wind_speed": speed,
            "wind_direction": direction,
        }
    )
    result = walk_forward_forecast(frame, holdout_days=1)
    assert set(result["target"]) == {"wind_speed", "u", "v"}
    assert set(result["horizon_minutes"]) == {10, 30, 60}
    issue_times = pd.to_datetime(result["issue_time"]).drop_duplicates().sort_values()
    assert (issue_times.diff().dropna() == pd.Timedelta(minutes=10)).all()
    persistence = summarize_forecast(result).loc[
        lambda metrics: metrics["model"].eq("persistence")
    ]
    assert persistence["skill_vs_persistence"].abs().max() < 1e-12


def test_reporting_checks_real_airtime_against_thirty_second_budget():
    count = 4320
    times = pd.date_range("2026-09-01", periods=count, freq="20s", tz="UTC")
    frame = pd.DataFrame(
        {"grid_time": times, "wind_speed": np.sin(np.arange(count) / 50) + 2}
    )
    results = simulate_reporting(frame).set_index("policy")
    three_minute = results.loc["fixed_3min"]
    assert three_minute["reported_frames_per_day"] == pytest.approx(480)
    assert three_minute["airtime_seconds_per_day"] > 30
    assert not three_minute["within_30s_day_budget"]


def test_reporting_accepts_read_only_speed_data_with_missing_grid_slots():
    times = pd.date_range("2026-09-01", periods=4, freq="20s", tz="UTC")
    speeds = np.array([1.0, 2.0, np.nan, 2.5])
    speeds.setflags(write=False)
    frame = pd.DataFrame(
        {
            "grid_time": times,
            "grid_status": ["observed", "observed", "lost_frame", "observed"],
            "wind_speed": speeds,
        }
    )
    frame["wind_speed"].to_numpy(copy=False).setflags(write=False)
    results = simulate_reporting(frame)
    assert len(results) == 6
    assert frame["grid_status"].iloc[2] == "lost_frame"


def test_reference_comparison_rejects_timezone_naive_input():
    sensor = pd.DataFrame({"grid_time": ["2026-09-01 00:00:00"], "temperature": [20.0]})
    reference = pd.DataFrame({"timestamp": ["2026-09-01T00:00:00Z"], "temperature": [19.0]})
    with pytest.raises(ValueError, match="timezone"):
        compare_reference(sensor, reference)
