"""Input adapters for decoded TTN uplinks and flat CSV exports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


FIELD_ALIASES = {
    "wind_speed": ("wind_speed", "speed"),
    "wind_direction": ("wind_direction", "direction"),
    "gust": ("gust", "wind_gust"),
    "temperature": ("temperature", "air_temperature"),
}


def _first(mapping: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        value = mapping.get(key)
        if value is not None:
            return value
    return default


def _flatten_uplink(message: dict[str, Any]) -> dict[str, Any]:
    uplink = message.get("uplink_message", message)
    if not isinstance(uplink, dict):
        raise ValueError("TTN uplink_message must be an object")

    decoded = uplink.get("decoded_payload", {})
    if not isinstance(decoded, dict):
        decoded = {}
    metadata = uplink.get("rx_metadata", [])
    gateway = metadata[0] if isinstance(metadata, list) and metadata else {}
    if not isinstance(gateway, dict):
        gateway = {}
    settings = uplink.get("settings", {})
    data_rate = settings.get("data_rate", {}) if isinstance(settings, dict) else {}
    lora = data_rate.get("lora", {}) if isinstance(data_rate, dict) else {}
    spreading_factor = lora.get("spreading_factor") if isinstance(lora, dict) else None
    bandwidth = lora.get("bandwidth") if isinstance(lora, dict) else None
    normalized_rate = (
        f"SF{spreading_factor}BW{int(bandwidth) // 1000}"
        if spreading_factor is not None and bandwidth is not None
        else _first(settings, "data_rate")
    )
    end_device = message.get("end_device_ids", {})
    if not isinstance(end_device, dict):
        end_device = {}
    gateway_ids = gateway.get("gateway_ids", {})
    if not isinstance(gateway_ids, dict):
        gateway_ids = {}

    row: dict[str, Any] = {
        "received_at": _first(message, "received_at", default=_first(uplink, "received_at")),
        "device_id": _first(end_device, "device_id", default=_first(message, "device_id")),
        "f_cnt": _first(uplink, "f_cnt", default=_first(message, "f_cnt")),
        "rssi": _first(gateway, "rssi"),
        "snr": _first(gateway, "snr"),
        "data_rate": normalized_rate,
        "gateway_id": _first(gateway_ids, "gateway_id"),
    }
    for canonical, aliases in FIELD_ALIASES.items():
        row[canonical] = next((decoded[key] for key in aliases if key in decoded), None)

    # Also accept an already flattened TTN message used by bridge exports.
    for key in ("received_at", "device_id", "f_cnt", "rssi", "snr", "data_rate", "gateway_id"):
        row[key] = row[key] if row[key] is not None else message.get(key)
    for canonical, aliases in FIELD_ALIASES.items():
        if row[canonical] is None:
            row[canonical] = next((message[key] for key in aliases if key in message), None)
    return row


def load_records(path: str | Path) -> pd.DataFrame:
    """Load TTN JSON/JSONL uplinks or a flat CSV without modifying the source."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Input file not found: {source}")

    suffix = source.suffix.lower()
    if suffix == ".csv":
        frame = pd.read_csv(source)
    elif suffix in {".json", ".jsonl", ".ndjson"}:
        text = source.read_text(encoding="utf-8")
        if suffix == ".json":
            payload = json.loads(text)
            messages = payload if isinstance(payload, list) else [payload]
        else:
            messages = [json.loads(line) for line in text.splitlines() if line.strip()]
        if not all(isinstance(item, dict) for item in messages):
            raise ValueError("Every JSON record must be an object")
        frame = pd.DataFrame([_flatten_uplink(item) for item in messages])
    else:
        raise ValueError("Supported inputs are .csv, .json, .jsonl, and .ndjson")

    for canonical, aliases in FIELD_ALIASES.items():
        if canonical not in frame.columns:
            alias = next((name for name in aliases if name in frame.columns), None)
            if alias is not None:
                frame = frame.rename(columns={alias: canonical})
            else:
                frame[canonical] = pd.NA
    if "received_at" not in frame.columns and "timestamp" in frame.columns:
        frame = frame.rename(columns={"timestamp": "received_at"})
    if "f_cnt" not in frame.columns:
        frame["f_cnt"] = pd.NA
    if "device_id" not in frame.columns:
        frame["device_id"] = "unknown"
    return frame


def write_jsonl(records: list[dict[str, Any]], path: str | Path) -> None:
    """Write generated uplinks as line-delimited JSON for reproducible examples."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, separators=(",", ":"), allow_nan=False))
            stream.write("\n")
