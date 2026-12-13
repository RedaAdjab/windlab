"""Deterministic synthetic uplinks for smoke tests and reproducible demos."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator

import numpy as np


def iter_demo_uplinks(days: int = 10, seed: int = 42) -> Iterator[dict[str, object]]:
    if days < 4:
        raise ValueError("The complete demo needs at least 4 days for training and holdout")
    rng = np.random.default_rng(seed)
    start = datetime(2026, 9, 1, tzinfo=timezone.utc)
    slots_per_day = 4320
    total_slots = days * slots_per_day
    counter = 0
    for slot in range(total_slots):
        if slot == total_slots // 2:
            counter = 0
        elapsed = timedelta(seconds=20 * slot)
        received = start + elapsed
        if slot % 503 == 0 and slot:
            received -= timedelta(seconds=1)
        hour = (slot % slots_per_day) / 180
        daily_cycle = np.sin(2 * np.pi * (hour - 7) / 24)
        speed = float(max(0.05, 2.4 + 1.25 * daily_cycle + rng.normal(0, 0.35)))
        direction = float((205 + 38 * np.sin(2 * np.pi * hour / 24) + rng.normal(0, 8)) % 360)
        gust = float(speed + max(0.05, rng.normal(1.0, 0.35)))
        temperature = float(16 + 7 * np.sin(2 * np.pi * (hour - 8) / 24) + rng.normal(0, 0.25))
        if slot % 1873 == 0 and slot:
            speed = direction = gust = temperature = 0.0
        if slot % 997 != 0:
            yield {
                "received_at": received.isoformat().replace("+00:00", "Z"),
                "end_device_ids": {"device_id": "demo-wind-node"},
                "uplink_message": {
                    "f_cnt": counter,
                    "decoded_payload": {
                        "wind_speed": round(speed, 2),
                        "wind_direction": round(direction, 1),
                        "gust": round(gust, 2),
                        "temperature": round(temperature, 1),
                    },
                    "rx_metadata": [
                        {
                            "gateway_ids": {"gateway_id": "demo-gateway"},
                            "rssi": -105,
                            "snr": 7.5,
                        }
                    ],
                    "settings": {"data_rate": {"lora": {"spreading_factor": 7, "bandwidth": 125000}}},
                },
            }
        counter += 1


def write_demo_uplinks(path: str | Path, days: int = 10, seed: int = 42) -> int:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with destination.open("w", encoding="utf-8", newline="\n") as stream:
        for record in iter_demo_uplinks(days, seed):
            stream.write(json.dumps(record, separators=(",", ":"), allow_nan=False))
            stream.write("\n")
            count += 1
    return count
