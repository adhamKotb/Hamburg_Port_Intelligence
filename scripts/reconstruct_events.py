"""Reconstruct heuristic port events from raw AISstream position pings.

Stage 2 turns raw pings into an inferred event timeline. These rules are
learning-project heuristics, not official Hamburg Port operational logic.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


POSITION_MESSAGE_TYPES = {
    "PositionReport",
    "StandardClassBPositionReport",
    "ExtendedClassBPositionReport",
}

HAMBURG_ELBE_BOUNDING_BOXES = [
    [[53.45, 8.55], [53.95, 9.75]],
    [[53.42, 9.70], [53.65, 10.25]],
]

# A rough proxy for berth-adjacent Hamburg port space. We use this simple
# rectangle because Stage 2 has no berth allocation feed or official berth
# polygons. Later stages can replace it with real GIS boundaries.
BERTH_PROXY = {
    "min_lat": 53.49,
    "max_lat": 53.57,
    "min_lon": 9.84,
    "max_lon": 10.08,
}

ANCHOR_OR_WAITING_STATUSES = {1, 3}  # At anchor, restricted maneuverability.
MOORED_STATUS = 5
EVENT_ORDER = {
    "INITIAL_PRESENCE": 0,
    "ARRIVAL_INFERRED": 1,
    "ANCHORAGE_WAITING": 2,
    "BERTH": 3,
    "DEPARTURE_INFERRED": 4,
    "TRACK_ENDED_INSIDE_AREA": 5,
    "STILL_PRESENT_AT_END": 6,
}


@dataclass(frozen=True)
class Ping:
    mmsi: str
    vessel_name: str
    timestamp: datetime
    lat: float
    lon: float
    sog: float | None
    cog: float | None
    true_heading: int | None
    nav_status: int | None
    message_type: str


@dataclass(frozen=True)
class Event:
    mmsi: str
    vessel_name: str
    event_type: str
    start_time_utc: datetime
    end_time_utc: datetime
    duration_minutes: float
    start_lat: float
    start_lon: float
    end_lat: float
    end_lon: float
    ping_count: int
    confidence: str
    reason: str


def clean_name(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return value.strip().strip("@")


def parse_aisstream_time(value: Any) -> datetime | None:
    if not value:
        return None

    text = str(value).strip()
    if text.endswith("Z"):
        try:
            return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(timezone.utc)
        except ValueError:
            return None

    # AISstream metadata looks like:
    # 2026-06-20 17:03:55.886140798 +0000 UTC
    # Python supports microseconds, so we truncate nanoseconds to six digits.
    match = re.match(
        r"^(?P<base>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})"
        r"(?:\.(?P<fraction>\d+))? \+0000 UTC$",
        text,
    )
    if not match:
        return None

    fraction = (match.group("fraction") or "0")[:6].ljust(6, "0")
    normalized = f"{match.group('base')}.{fraction}"
    return datetime.strptime(normalized, "%Y-%m-%d %H:%M:%S.%f").replace(tzinfo=timezone.utc)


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


def as_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def as_int(value: Any) -> int | None:
    if value in (None, ""):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def parse_ping(line: str) -> Ping | None:
    try:
        record = json.loads(line)
    except json.JSONDecodeError:
        return None

    payload = get_payload(record)
    message_type = str(payload.get("MessageType", ""))
    if message_type not in POSITION_MESSAGE_TYPES:
        return None

    metadata = get_metadata(payload)
    body = get_message_body(payload)
    if body.get("Valid") is False:
        return None

    mmsi = metadata.get("MMSI") or body.get("UserID")
    lat = as_float(body.get("Latitude", metadata.get("latitude", metadata.get("Latitude"))))
    lon = as_float(body.get("Longitude", metadata.get("longitude", metadata.get("Longitude"))))
    if mmsi in (None, "") or lat is None or lon is None:
        return None

    timestamp = parse_aisstream_time(metadata.get("time_utc")) or parse_aisstream_time(
        record.get("received_at_utc")
    )
    if timestamp is None:
        return None

    return Ping(
        mmsi=str(mmsi),
        vessel_name=clean_name(metadata.get("ShipName")),
        timestamp=timestamp,
        lat=lat,
        lon=lon,
        sog=as_float(body.get("Sog")),
        cog=as_float(body.get("Cog")),
        true_heading=as_int(body.get("TrueHeading")),
        nav_status=as_int(body.get("NavigationalStatus")),
        message_type=message_type,
    )


def load_position_pings(paths: list[Path]) -> dict[str, list[Ping]]:
    by_mmsi: dict[str, list[Ping]] = defaultdict(list)
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                ping = parse_ping(line)
                if ping:
                    by_mmsi[ping.mmsi].append(ping)

    for pings in by_mmsi.values():
        pings.sort(key=lambda item: item.timestamp)
    return dict(by_mmsi)


def inside_box(lat: float, lon: float, box: list[list[float]]) -> bool:
    min_lat = min(box[0][0], box[1][0])
    max_lat = max(box[0][0], box[1][0])
    min_lon = min(box[0][1], box[1][1])
    max_lon = max(box[0][1], box[1][1])
    return min_lat <= lat <= max_lat and min_lon <= lon <= max_lon


def near_capture_boundary(lat: float, lon: float, tolerance_degrees: float = 0.02) -> bool:
    for box in HAMBURG_ELBE_BOUNDING_BOXES:
        if not inside_box(lat, lon, box):
            continue
        min_lat = min(box[0][0], box[1][0])
        max_lat = max(box[0][0], box[1][0])
        min_lon = min(box[0][1], box[1][1])
        max_lon = max(box[0][1], box[1][1])
        if min(lat - min_lat, max_lat - lat, lon - min_lon, max_lon - lon) <= tolerance_degrees:
            return True
    return False


def in_berth_proxy(lat: float, lon: float) -> bool:
    return (
        BERTH_PROXY["min_lat"] <= lat <= BERTH_PROXY["max_lat"]
        and BERTH_PROXY["min_lon"] <= lon <= BERTH_PROXY["max_lon"]
    )


def classify_ping_state(ping: Ping, stationary_speed_knots: float) -> str:
    if ping.sog is None:
        return "UNKNOWN"

    stationary = ping.sog <= stationary_speed_knots
    if stationary and in_berth_proxy(ping.lat, ping.lon):
        return "BERTH_CANDIDATE"

    if stationary and (
        ping.nav_status in ANCHOR_OR_WAITING_STATUSES or not in_berth_proxy(ping.lat, ping.lon)
    ):
        return "WAITING_CANDIDATE"

    return "MOVING_OR_TRANSIT"


def vessel_display_name(pings: list[Ping]) -> str:
    names = [ping.vessel_name for ping in pings if ping.vessel_name]
    if not names:
        return ""
    return max(set(names), key=names.count)


def confidence_for_stationary_event(event_type: str, pings: list[Ping], duration_minutes: float) -> str:
    statuses = {ping.nav_status for ping in pings if ping.nav_status is not None}
    if event_type == "BERTH" and MOORED_STATUS in statuses and duration_minutes >= 10:
        return "medium"
    if event_type == "ANCHORAGE_WAITING" and statuses.intersection(ANCHOR_OR_WAITING_STATUSES):
        return "medium"
    if duration_minutes >= 15 and len(pings) >= 4:
        return "medium"
    return "low"


def make_event(
    *,
    mmsi: str,
    vessel_name: str,
    event_type: str,
    pings: list[Ping],
    confidence: str,
    reason: str,
) -> Event:
    start = pings[0]
    end = pings[-1]
    duration = max(0.0, (end.timestamp - start.timestamp).total_seconds() / 60)
    return Event(
        mmsi=mmsi,
        vessel_name=vessel_name,
        event_type=event_type,
        start_time_utc=start.timestamp,
        end_time_utc=end.timestamp,
        duration_minutes=round(duration, 2),
        start_lat=start.lat,
        start_lon=start.lon,
        end_lat=end.lat,
        end_lon=end.lon,
        ping_count=len(pings),
        confidence=confidence,
        reason=reason,
    )


def reconstruct_stationary_events(
    pings: list[Ping],
    *,
    stationary_speed_knots: float,
    waiting_min_minutes: float,
    berth_min_minutes: float,
    max_gap_minutes: float,
) -> list[Event]:
    events: list[Event] = []
    vessel_name = vessel_display_name(pings)
    current_state = ""
    current_segment: list[Ping] = []
    max_gap = timedelta(minutes=max_gap_minutes)

    def flush_segment() -> None:
        nonlocal current_segment, current_state
        if not current_segment:
            return

        duration_minutes = (
            current_segment[-1].timestamp - current_segment[0].timestamp
        ).total_seconds() / 60

        if current_state == "BERTH_CANDIDATE" and duration_minutes >= berth_min_minutes:
            confidence = confidence_for_stationary_event("BERTH", current_segment, duration_minutes)
            events.append(
                make_event(
                    mmsi=current_segment[0].mmsi,
                    vessel_name=vessel_name,
                    event_type="BERTH",
                    pings=current_segment,
                    confidence=confidence,
                    reason=(
                        f"SOG <= {stationary_speed_knots} kn inside rough berth proxy "
                        f"for >= {berth_min_minutes} min."
                    ),
                )
            )
        elif current_state == "WAITING_CANDIDATE" and duration_minutes >= waiting_min_minutes:
            confidence = confidence_for_stationary_event(
                "ANCHORAGE_WAITING", current_segment, duration_minutes
            )
            events.append(
                make_event(
                    mmsi=current_segment[0].mmsi,
                    vessel_name=vessel_name,
                    event_type="ANCHORAGE_WAITING",
                    pings=current_segment,
                    confidence=confidence,
                    reason=(
                        f"SOG <= {stationary_speed_knots} kn outside berth proxy "
                        f"for >= {waiting_min_minutes} min."
                    ),
                )
            )

        current_segment = []
        current_state = ""

    for ping in pings:
        state = classify_ping_state(ping, stationary_speed_knots)
        gap_break = bool(current_segment and ping.timestamp - current_segment[-1].timestamp > max_gap)
        state_break = bool(current_segment and state != current_state)
        if gap_break or state_break:
            flush_segment()

        current_state = state
        current_segment.append(ping)

    flush_segment()
    return events


def reconstruct_boundary_events(
    pings: list[Ping],
    *,
    capture_start: datetime,
    capture_end: datetime,
    boundary_grace_minutes: float,
) -> list[Event]:
    vessel_name = vessel_display_name(pings)
    events: list[Event] = []
    first = pings[0]
    last = pings[-1]
    grace = timedelta(minutes=boundary_grace_minutes)

    if first.timestamp > capture_start + grace:
        confidence = "medium" if near_capture_boundary(first.lat, first.lon) or (first.sog or 0) > 1 else "low"
        reason = (
            "First observed ping occurred after capture start; AISstream only emits inside "
            "our boxes, so this is an inferred entry into the capture area."
        )
        events.append(
            make_event(
                mmsi=first.mmsi,
                vessel_name=vessel_name,
                event_type="ARRIVAL_INFERRED",
                pings=[first],
                confidence=confidence,
                reason=reason,
            )
        )
    else:
        events.append(
            make_event(
                mmsi=first.mmsi,
                vessel_name=vessel_name,
                event_type="INITIAL_PRESENCE",
                pings=[first],
                confidence="low",
                reason=(
                    "Vessel was already visible near the beginning of the capture, so we "
                    "cannot claim this was a true arrival."
                ),
            )
        )

    if last.timestamp < capture_end - grace:
        likely_left = near_capture_boundary(last.lat, last.lon) or (last.sog or 0) > 1
        event_type = "DEPARTURE_INFERRED" if likely_left else "TRACK_ENDED_INSIDE_AREA"
        confidence = "medium" if likely_left else "low"
        reason = (
            "Last observed ping ended before capture end and was near a boundary or moving."
            if likely_left
            else "Last observed ping ended before capture end but not near a boundary; this may be signal loss or sparse reporting."
        )
        events.append(
            make_event(
                mmsi=last.mmsi,
                vessel_name=vessel_name,
                event_type=event_type,
                pings=[last],
                confidence=confidence,
                reason=reason,
            )
        )
    else:
        events.append(
            make_event(
                mmsi=last.mmsi,
                vessel_name=vessel_name,
                event_type="STILL_PRESENT_AT_END",
                pings=[last],
                confidence="low",
                reason="Vessel was still visible near the end of the capture window.",
            )
        )

    return events


def reconstruct_events(
    by_mmsi: dict[str, list[Ping]],
    *,
    stationary_speed_knots: float,
    waiting_min_minutes: float,
    berth_min_minutes: float,
    max_gap_minutes: float,
    boundary_grace_minutes: float,
) -> tuple[list[Event], list[dict[str, Any]]]:
    all_pings = [ping for pings in by_mmsi.values() for ping in pings]
    capture_start = min(ping.timestamp for ping in all_pings)
    capture_end = max(ping.timestamp for ping in all_pings)

    events: list[Event] = []
    summaries: list[dict[str, Any]] = []

    for mmsi, pings in sorted(by_mmsi.items()):
        if not pings:
            continue

        vessel_events = []
        vessel_events.extend(
            reconstruct_boundary_events(
                pings,
                capture_start=capture_start,
                capture_end=capture_end,
                boundary_grace_minutes=boundary_grace_minutes,
            )
        )
        vessel_events.extend(
            reconstruct_stationary_events(
                pings,
                stationary_speed_knots=stationary_speed_knots,
                waiting_min_minutes=waiting_min_minutes,
                berth_min_minutes=berth_min_minutes,
                max_gap_minutes=max_gap_minutes,
            )
        )
        vessel_events.sort(
            key=lambda event: (event.start_time_utc, EVENT_ORDER.get(event.event_type, 99))
        )
        events.extend(vessel_events)

        event_types = {event.event_type for event in vessel_events}
        has_arrival = "ARRIVAL_INFERRED" in event_types
        has_departure = "DEPARTURE_INFERRED" in event_types
        track_minutes = (pings[-1].timestamp - pings[0].timestamp).total_seconds() / 60
        candidate_cycle = has_arrival and has_departure
        # A single first/last ping can look like a full cycle if we are too
        # literal. Requiring multiple pings and several minutes keeps the
        # summary from overstating what a short smoke test can prove.
        full_cycle = candidate_cycle and len(pings) >= 3 and track_minutes >= 5
        confidence = "medium" if full_cycle and track_minutes >= 15 and len(pings) >= 6 else "low"
        notes = []
        if "INITIAL_PRESENCE" in event_types:
            notes.append("already inside capture at start")
        if "STILL_PRESENT_AT_END" in event_types:
            notes.append("still inside capture at end")
        if "TRACK_ENDED_INSIDE_AREA" in event_types:
            notes.append("track ended away from boundary")
        if candidate_cycle and not full_cycle:
            notes.append("arrival/departure candidate too sparse")
        if not full_cycle:
            notes.append("no full arrival-to-departure cycle")

        summaries.append(
            {
                "mmsi": mmsi,
                "vessel_name": vessel_display_name(pings),
                "ping_count": len(pings),
                "first_seen_utc": pings[0].timestamp.isoformat(),
                "last_seen_utc": pings[-1].timestamp.isoformat(),
                "track_minutes": round(track_minutes, 2),
                "events_count": len(vessel_events),
                "has_arrival": has_arrival,
                "has_departure": has_departure,
                "candidate_arrival_departure_cycle": candidate_cycle,
                "full_cycle_reconstructed": full_cycle,
                "confidence": confidence,
                "notes": "; ".join(notes),
            }
        )

    return events, summaries


def event_to_row(event: Event) -> dict[str, Any]:
    return {
        "mmsi": event.mmsi,
        "vessel_name": event.vessel_name,
        "event_type": event.event_type,
        "start_time_utc": event.start_time_utc.isoformat(),
        "end_time_utc": event.end_time_utc.isoformat(),
        "duration_minutes": event.duration_minutes,
        "start_lat": round(event.start_lat, 6),
        "start_lon": round(event.start_lon, 6),
        "end_lat": round(event.end_lat, 6),
        "end_lon": round(event.end_lon, 6),
        "ping_count": event.ping_count,
        "confidence": event.confidence,
        "reason": event.reason,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def default_raw_files() -> list[Path]:
    candidates = sorted(
        path
        for path in Path("data/raw").glob("aisstream_hamburg_*.jsonl")
        if path.stat().st_size > 0
    )
    if not candidates:
        raise SystemExit("No non-empty raw AIS files found in data/raw. Run Stage 1 first.")
    return candidates


def resolve_input_paths(inputs: list[Path] | None) -> list[Path]:
    if not inputs:
        return default_raw_files()

    paths: list[Path] = []
    for item in inputs:
        if item.is_dir():
            paths.extend(sorted(path for path in item.glob("*.jsonl") if path.stat().st_size > 0))
        elif any(char in str(item) for char in ["*", "?"]):
            paths.extend(sorted(path for path in Path().glob(str(item)) if path.stat().st_size > 0))
        elif item.exists() and item.stat().st_size > 0:
            paths.append(item)

    if not paths:
        raise SystemExit("No non-empty raw AIS input files found.")

    # Keep a stable order and avoid duplicate paths if a user passes overlapping inputs.
    return sorted(set(paths))


def print_sample_timelines(events: list[Event], summaries: list[dict[str, Any]], sample_count: int) -> None:
    events_by_mmsi: dict[str, list[Event]] = defaultdict(list)
    for event in events:
        events_by_mmsi[event.mmsi].append(event)

    def score(summary: dict[str, Any]) -> tuple[int, int, float]:
        mmsi = summary["mmsi"]
        vessel_events = events_by_mmsi[mmsi]
        meaningful = sum(
            event.event_type in {"ARRIVAL_INFERRED", "ANCHORAGE_WAITING", "BERTH", "DEPARTURE_INFERRED"}
            for event in vessel_events
        )
        return (meaningful, int(summary["ping_count"]), float(summary["track_minutes"]))

    selected = sorted(summaries, key=score, reverse=True)[:sample_count]
    print("\nExample vessel timelines")
    for summary in selected:
        label = summary["vessel_name"] or "unknown name"
        print(f"\nMMSI {summary['mmsi']} ({label})")
        for event in events_by_mmsi[summary["mmsi"]]:
            print(
                "  "
                f"{event.event_type}: {event.start_time_utc.isoformat()} -> "
                f"{event.end_time_utc.isoformat()} "
                f"({event.duration_minutes:.2f} min, {event.confidence})"
            )
            print(f"    {event.reason}")


def print_summary(events: list[Event], summaries: list[dict[str, Any]], by_mmsi: dict[str, list[Ping]]) -> None:
    all_pings = [ping for pings in by_mmsi.values() for ping in pings]
    capture_start = min(ping.timestamp for ping in all_pings)
    capture_end = max(ping.timestamp for ping in all_pings)

    event_counts: dict[str, int] = defaultdict(int)
    for event in events:
        event_counts[event.event_type] += 1

    full_cycles = sum(1 for summary in summaries if summary["full_cycle_reconstructed"])
    print("Stage 2 reconstruction summary")
    print(f"  Capture span: {capture_start.isoformat()} -> {capture_end.isoformat()}")
    print(f"  Position pings used: {len(all_pings)}")
    print(f"  Vessels with position pings: {len(by_mmsi)}")
    print(f"  Full arrival-to-departure cycles reconstructed: {full_cycles}")
    print("  Event counts:")
    for event_type, count in sorted(event_counts.items()):
        print(f"    {event_type}: {count}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reconstruct heuristic Hamburg port events from raw AISstream JSONL."
    )
    parser.add_argument(
        "--input",
        type=Path,
        nargs="*",
        default=None,
        help="Raw Stage 1 JSONL input file(s), directory, or glob. Defaults to all non-empty data/raw captures.",
    )
    parser.add_argument(
        "--events-output",
        type=Path,
        default=Path("data/processed/stage2_events.csv"),
        help="Event timeline CSV output.",
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=Path("data/processed/stage2_vessel_summary.csv"),
        help="Per-vessel summary CSV output.",
    )
    parser.add_argument("--stationary-speed-knots", type=float, default=0.5)
    parser.add_argument("--waiting-min-minutes", type=float, default=5.0)
    parser.add_argument("--berth-min-minutes", type=float, default=10.0)
    parser.add_argument("--max-gap-minutes", type=float, default=5.0)
    parser.add_argument("--boundary-grace-minutes", type=float, default=5.0)
    parser.add_argument("--sample-count", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_paths = resolve_input_paths(args.input)
    by_mmsi = load_position_pings(input_paths)
    if not by_mmsi:
        raise SystemExit(f"No position pings found in {len(input_paths)} input file(s).")

    events, summaries = reconstruct_events(
        by_mmsi,
        stationary_speed_knots=args.stationary_speed_knots,
        waiting_min_minutes=args.waiting_min_minutes,
        berth_min_minutes=args.berth_min_minutes,
        max_gap_minutes=args.max_gap_minutes,
        boundary_grace_minutes=args.boundary_grace_minutes,
    )

    write_csv(args.events_output, [event_to_row(event) for event in events])
    write_csv(args.summary_output, summaries)

    print("Input files:")
    for path in input_paths:
        print(f"  {path}")
    print_summary(events, summaries, by_mmsi)
    print(f"  Events output: {args.events_output}")
    print(f"  Vessel summary output: {args.summary_output}")
    print_sample_timelines(events, summaries, args.sample_count)


if __name__ == "__main__":
    main()
