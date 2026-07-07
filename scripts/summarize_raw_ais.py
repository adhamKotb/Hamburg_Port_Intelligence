"""Summarize a Stage 1 AISstream JSONL capture without changing the raw data."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


POSITION_LIKE_TYPES = {
    "PositionReport",
    "StandardClassBPositionReport",
    "ExtendedClassBPositionReport",
}


def get_payload(record: dict[str, Any]) -> dict[str, Any]:
    payload = record.get("payload", record)
    return payload if isinstance(payload, dict) else {}


def get_metadata(payload: dict[str, Any]) -> dict[str, Any]:
    metadata = payload.get("MetaData") or payload.get("Metadata") or {}
    return metadata if isinstance(metadata, dict) else {}


def get_message_body(payload: dict[str, Any]) -> dict[str, Any]:
    message_type = payload.get("MessageType")
    message = payload.get("Message")
    if isinstance(message, dict) and isinstance(message_type, str):
        body = message.get(message_type)
        if isinstance(body, dict):
            return body
    return {}


def extract_mmsi(payload: dict[str, Any]) -> str | None:
    metadata = get_metadata(payload)
    body = get_message_body(payload)
    mmsi = metadata.get("MMSI") or body.get("UserID")
    return str(mmsi) if mmsi not in (None, "") else None


def extract_ship_name(payload: dict[str, Any]) -> str | None:
    metadata = get_metadata(payload)
    body = get_message_body(payload)
    name = metadata.get("ShipName") or body.get("Name")
    if not isinstance(name, str):
        return None
    cleaned = name.strip().strip("@")
    return cleaned or None


def has_position(payload: dict[str, Any]) -> bool:
    metadata = get_metadata(payload)
    body = get_message_body(payload)
    lat = metadata.get("Latitude", metadata.get("latitude", body.get("Latitude")))
    lon = metadata.get("Longitude", metadata.get("longitude", body.get("Longitude")))
    return lat is not None and lon is not None


def summarize(path: Path) -> None:
    total_records = 0
    malformed_lines = 0
    message_types: Counter[str] = Counter()
    unique_mmsi: set[str] = set()
    names_by_mmsi: dict[str, set[str]] = defaultdict(set)
    missing_mmsi = 0
    missing_position = 0
    static_messages = 0
    blank_destination = 0
    zero_eta = 0

    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            total_records += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                malformed_lines += 1
                continue

            payload = get_payload(record)
            message_type = str(payload.get("MessageType", "Unknown"))
            message_types[message_type] += 1

            mmsi = extract_mmsi(payload)
            if mmsi:
                unique_mmsi.add(mmsi)
                name = extract_ship_name(payload)
                if name:
                    names_by_mmsi[mmsi].add(name)
            else:
                missing_mmsi += 1

            if message_type in POSITION_LIKE_TYPES and not has_position(payload):
                missing_position += 1

            if message_type == "ShipStaticData":
                static_messages += 1
                body = get_message_body(payload)
                destination = str(body.get("Destination") or "").strip().strip("@")
                eta = body.get("Eta") if isinstance(body.get("Eta"), dict) else {}
                if not destination:
                    blank_destination += 1
                # AIS ETA has no year. All-zero ETA usually means unknown or not maintained,
                # so we count it as a quality signal rather than treating it as a real date.
                if not eta or all(int(eta.get(part, 0) or 0) == 0 for part in ["Month", "Day", "Hour", "Minute"]):
                    zero_eta += 1

    suspicious_name_changes = {
        mmsi: sorted(names)
        for mmsi, names in names_by_mmsi.items()
        if len(names) > 1
    }

    print(f"Summary for {path}")
    print(f"  JSONL records: {total_records}")
    print(f"  Malformed JSON lines: {malformed_lines}")
    print(f"  Unique MMSI values: {len(unique_mmsi)}")
    print(f"  Messages missing MMSI/UserID: {missing_mmsi}")
    print(f"  Position-like messages missing coordinates: {missing_position}")
    print("  Message types:")
    for message_type, count in message_types.most_common():
        print(f"    {message_type}: {count}")
    print(f"  ShipStaticData messages: {static_messages}")
    print(f"  ShipStaticData blank destinations: {blank_destination}")
    print(f"  ShipStaticData zero/unknown ETA values: {zero_eta}")
    print(f"  MMSIs with multiple observed names: {len(suspicious_name_changes)}")
    for mmsi, names in list(suspicious_name_changes.items())[:10]:
        print(f"    {mmsi}: {', '.join(names[:5])}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize a raw AISstream JSONL capture.")
    parser.add_argument("jsonl_path", type=Path, help="Path written by collect_aisstream.py")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summarize(args.jsonl_path)


if __name__ == "__main__":
    main()
