"""Stage 4 anomaly detection for reconstructed Hamburg AIS behavior.

This module is intentionally rule/statistics based. The goal is to make every
flag inspectable, the same way a rule-based invoice validation system should be
able to explain which rule fired and why.

All outputs are operational pattern flags for portfolio/demonstration purposes.
They are not claims of wrongdoing and should not be used for surveillance or
sanctions-style monitoring of specific vessels.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from reconstruct_events import (
    ANCHOR_OR_WAITING_STATUSES,
    MOORED_STATUS,
    get_message_body,
    get_metadata,
    get_payload,
    in_berth_proxy,
    load_position_pings,
    parse_aisstream_time,
)
from stage3_eda import extract_vessel_types, quantile


MPL_CACHE_DIR = Path("data/processed/.matplotlib-cache")
MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR.resolve()))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


STATIONARY_EVENT_TYPES = {"ANCHORAGE_WAITING", "BERTH"}
EXPECTED_STATIONARY_STATUSES = set(ANCHOR_OR_WAITING_STATUSES) | {MOORED_STATUS}
LOCAL_TZ = timezone(timedelta(hours=2), name="Europe/Berlin CEST")


@dataclass(frozen=True)
class DurationBaseline:
    event_type: str
    vessel_type: str
    scope: str
    count: int
    q1: float
    median: float
    q3: float
    iqr: float
    upper_threshold_minutes: float


@dataclass(frozen=True)
class StaticEtaRecord:
    mmsi: str
    recorded_at_utc: datetime
    eta_utc: datetime
    destination: str
    hamburg_like_destination: bool


def read_events(path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            row["duration_minutes"] = float(row["duration_minutes"])
            row["ping_count"] = int(row["ping_count"])
            row["start_dt_utc"] = datetime.fromisoformat(row["start_time_utc"])
            row["end_dt_utc"] = datetime.fromisoformat(row["end_time_utc"])
            events.append(row)
    return events


def non_empty_raw_files(raw_dir: Path) -> list[Path]:
    return sorted(path for path in raw_dir.glob("aisstream_hamburg_*.jsonl") if path.stat().st_size > 0)


def make_vessel_keys(mmsi_values: set[str]) -> dict[str, str]:
    """Use stable anonymous keys so reports discuss patterns, not named vessels."""

    return {mmsi: f"VESSEL_{index:04d}" for index, mmsi in enumerate(sorted(mmsi_values), start=1)}


def build_duration_baseline(
    event_type: str,
    vessel_type: str,
    scope: str,
    values: list[float],
) -> DurationBaseline:
    ordered = sorted(values)
    q1 = quantile(ordered, 0.25)
    median = statistics.median(ordered)
    q3 = quantile(ordered, 0.75)
    iqr = q3 - q1

    # IQR is robust for the skewed right-tail distributions we saw in Stage 3.
    # A mean/std-dev z-score would let very long port stays pull the baseline up.
    upper_threshold = q3 + (1.5 * iqr)
    return DurationBaseline(
        event_type=event_type,
        vessel_type=vessel_type,
        scope=scope,
        count=len(ordered),
        q1=round(q1, 2),
        median=round(median, 2),
        q3=round(q3, 2),
        iqr=round(iqr, 2),
        upper_threshold_minutes=round(upper_threshold, 2),
    )


def build_duration_baselines(
    events: list[dict[str, Any]],
    vessel_types: dict[str, str],
    min_type_sample: int,
) -> tuple[dict[tuple[str, str], DurationBaseline], dict[str, DurationBaseline], list[dict[str, Any]]]:
    durations_by_event_type: dict[str, list[float]] = defaultdict(list)
    durations_by_type: dict[tuple[str, str], list[float]] = defaultdict(list)

    for event in events:
        event_type = event["event_type"]
        if event_type not in STATIONARY_EVENT_TYPES:
            continue
        vessel_type = vessel_types.get(event["mmsi"], "Unknown / not reported")
        duration = event["duration_minutes"]
        durations_by_event_type[event_type].append(duration)
        durations_by_type[(event_type, vessel_type)].append(duration)

    global_baselines = {
        event_type: build_duration_baseline(event_type, "ALL_TYPES", "global", values)
        for event_type, values in durations_by_event_type.items()
        if values
    }

    type_baselines: dict[tuple[str, str], DurationBaseline] = {}
    for (event_type, vessel_type), values in durations_by_type.items():
        if len(values) < min_type_sample:
            continue
        baseline = build_duration_baseline(event_type, vessel_type, "vessel_type", values)
        if baseline.iqr > 0:
            type_baselines[(event_type, vessel_type)] = baseline

    rows: list[dict[str, Any]] = []
    for baseline in sorted(
        list(global_baselines.values()) + list(type_baselines.values()),
        key=lambda item: (item.event_type, item.scope, item.vessel_type),
    ):
        rows.append(
            {
                "event_type": baseline.event_type,
                "vessel_type": baseline.vessel_type,
                "baseline_scope": baseline.scope,
                "count": baseline.count,
                "q1_minutes": baseline.q1,
                "median_minutes": baseline.median,
                "q3_minutes": baseline.q3,
                "iqr_minutes": baseline.iqr,
                "upper_threshold_minutes": baseline.upper_threshold_minutes,
            }
        )
    return type_baselines, global_baselines, rows


def select_baseline(
    event_type: str,
    vessel_type: str,
    type_baselines: dict[tuple[str, str], DurationBaseline],
    global_baselines: dict[str, DurationBaseline],
) -> DurationBaseline | None:
    return type_baselines.get((event_type, vessel_type)) or global_baselines.get(event_type)


def severity_from_duration(observed: float, baseline: DurationBaseline) -> str:
    if baseline.iqr > 0:
        score = (observed - baseline.q3) / baseline.iqr
        if score >= 4:
            return "high"
        if score >= 2.5:
            return "medium"
    if baseline.upper_threshold_minutes > 0 and observed >= baseline.upper_threshold_minutes * 2:
        return "high"
    return "low"


def detect_long_duration_anomalies(
    events: list[dict[str, Any]],
    vessel_types: dict[str, str],
    vessel_keys: dict[str, str],
    type_baselines: dict[tuple[str, str], DurationBaseline],
    global_baselines: dict[str, DurationBaseline],
) -> list[dict[str, Any]]:
    anomalies: list[dict[str, Any]] = []
    for event in events:
        event_type = event["event_type"]
        if event_type not in STATIONARY_EVENT_TYPES:
            continue

        vessel_type = vessel_types.get(event["mmsi"], "Unknown / not reported")
        baseline = select_baseline(event_type, vessel_type, type_baselines, global_baselines)
        if baseline is None:
            continue
        duration = event["duration_minutes"]
        if duration <= baseline.upper_threshold_minutes:
            continue

        if event_type == "ANCHORAGE_WAITING":
            anomaly_type = "LONG_ANCHORAGE_WAIT_BY_TYPE"
            readable_name = "anchorage/waiting episode"
        else:
            anomaly_type = "LONG_BERTH_DWELL_BY_TYPE"
            readable_name = "berth-like dwell episode"

        iqr_score = (duration - baseline.q3) / baseline.iqr if baseline.iqr else 0.0
        anomalies.append(
            {
                "anomaly_type": anomaly_type,
                "method": "IQR outlier",
                "severity": severity_from_duration(duration, baseline),
                "vessel_key": vessel_keys.get(event["mmsi"], "VESSEL_UNKNOWN"),
                "vessel_type": vessel_type,
                "start_time_utc": event["start_time_utc"],
                "end_time_utc": event["end_time_utc"],
                "duration_minutes": round(duration, 2),
                "observed_value": round(duration, 2),
                "expected_baseline": (
                    f"{baseline.scope}; q3={baseline.q3} min; "
                    f"iqr={baseline.iqr} min; n={baseline.count}"
                ),
                "threshold": baseline.upper_threshold_minutes,
                "score": round(iqr_score, 2),
                "confidence": event.get("confidence", ""),
                "evidence": (
                    f"{readable_name} lasted {duration:.2f} minutes, above the "
                    f"{baseline.scope} IQR threshold of {baseline.upper_threshold_minutes:.2f} minutes."
                ),
                "scope_note": "Operational pattern flag only; not a claim of wrongdoing.",
            }
        )
    return anomalies


def is_unexpected_open_water_low_speed(ping: Any, low_speed_knots: float) -> bool:
    if ping.sog is None or ping.sog > low_speed_knots:
        return False
    if in_berth_proxy(ping.lat, ping.lon):
        return False

    # If AIS status already says at anchor/moored/restricted, low speed is less
    # surprising. The flag is for low-speed behavior while status still looks
    # like transit or is missing, which is a useful data/operations review cue.
    return ping.nav_status not in EXPECTED_STATIONARY_STATUSES


def max_sog_near_segment(
    pings: list[Any],
    *,
    start_index: int,
    end_index: int,
    lookback_minutes: float,
) -> float:
    window = timedelta(minutes=lookback_minutes)
    start_time = pings[start_index].timestamp
    end_time = pings[end_index].timestamp
    values: list[float] = []

    for index in range(start_index - 1, -1, -1):
        ping = pings[index]
        if start_time - ping.timestamp > window:
            break
        if ping.sog is not None:
            values.append(float(ping.sog))

    for index in range(end_index + 1, len(pings)):
        ping = pings[index]
        if ping.timestamp - end_time > window:
            break
        if ping.sog is not None:
            values.append(float(ping.sog))

    return max(values) if values else 0.0


def detect_open_water_speed_drop_anomalies(
    raw_files: list[Path],
    vessel_types: dict[str, str],
    vessel_keys: dict[str, str],
    *,
    low_speed_knots: float,
    nearby_moving_speed_knots: float,
    min_duration_minutes: float,
    max_gap_minutes: float,
    lookback_minutes: float,
) -> list[dict[str, Any]]:
    anomalies: list[dict[str, Any]] = []
    pings_by_mmsi = load_position_pings(raw_files)
    max_gap = timedelta(minutes=max_gap_minutes)

    for mmsi, pings in pings_by_mmsi.items():
        start_index: int | None = None
        previous_index: int | None = None

        def flush(end_index: int | None) -> None:
            nonlocal start_index, previous_index
            if start_index is None or end_index is None or end_index < start_index:
                start_index = None
                previous_index = None
                return

            start_ping = pings[start_index]
            end_ping = pings[end_index]
            duration = (end_ping.timestamp - start_ping.timestamp).total_seconds() / 60
            ping_count = end_index - start_index + 1
            nearby_max_sog = max_sog_near_segment(
                pings,
                start_index=start_index,
                end_index=end_index,
                lookback_minutes=lookback_minutes,
            )

            if (
                duration >= min_duration_minutes
                and ping_count >= 3
                and nearby_max_sog >= nearby_moving_speed_knots
            ):
                severity = "high" if duration >= 60 else "medium" if duration >= 30 else "low"
                anomalies.append(
                    {
                        "anomaly_type": "OPEN_WATER_LOW_SPEED_WITH_TRANSIT_STATUS",
                        "method": "deterministic rule",
                        "severity": severity,
                        "vessel_key": vessel_keys.get(mmsi, "VESSEL_UNKNOWN"),
                        "vessel_type": vessel_types.get(mmsi, "Unknown / not reported"),
                        "start_time_utc": start_ping.timestamp.isoformat(),
                        "end_time_utc": end_ping.timestamp.isoformat(),
                        "duration_minutes": round(duration, 2),
                        "observed_value": f"SOG <= {low_speed_knots} kn",
                        "expected_baseline": (
                            "Low speed outside berth proxy is expected to align with "
                            "anchor/moored/restricted AIS status or a known dwell area."
                        ),
                        "threshold": f">= {min_duration_minutes} min and nearby SOG >= {nearby_moving_speed_knots} kn",
                        "score": round(nearby_max_sog, 2),
                        "confidence": "medium" if ping_count >= 5 else "low",
                        "evidence": (
                            f"{ping_count} consecutive low-speed pings outside the berth proxy "
                            f"for {duration:.2f} minutes while AIS status was not anchor/moored/restricted; "
                            f"nearby max SOG was {nearby_max_sog:.2f} kn."
                        ),
                        "scope_note": "Operational pattern flag only; not a claim of wrongdoing.",
                    }
                )

            start_index = None
            previous_index = None

        for index, ping in enumerate(pings):
            candidate = is_unexpected_open_water_low_speed(ping, low_speed_knots)
            if candidate and start_index is None:
                start_index = index
                previous_index = index
                continue

            if candidate and previous_index is not None:
                if ping.timestamp - pings[previous_index].timestamp <= max_gap:
                    previous_index = index
                    continue
                flush(previous_index)
                start_index = index
                previous_index = index
                continue

            if not candidate and start_index is not None:
                flush(previous_index)

        if start_index is not None:
            flush(previous_index)

    return anomalies


def destination_mentions_hamburg(destination: str) -> bool:
    normalized = " ".join(destination.upper().replace("-", " ").split())
    if not normalized:
        return False
    return any(term in normalized for term in {"HAMBURG", "HAMBUR", "DEHAM", "HBG", "HHLA"})


def parse_eta(eta: Any, reference_time: datetime) -> datetime | None:
    if not isinstance(eta, dict):
        return None
    try:
        month = int(eta.get("Month", 0) or 0)
        day = int(eta.get("Day", 0) or 0)
        hour = int(eta.get("Hour", 0) or 0)
        minute = int(eta.get("Minute", 0) or 0)
    except (TypeError, ValueError):
        return None

    if month == 0 or day == 0 or hour > 23 or minute > 59:
        return None

    try:
        eta_dt = datetime(reference_time.year, month, day, hour, minute, tzinfo=timezone.utc)
    except ValueError:
        return None

    # AIS ETA has no year, so infer the closest plausible year around the
    # receive time rather than treating month/day as a complete timestamp.
    if eta_dt < reference_time - timedelta(days=183):
        eta_dt = eta_dt.replace(year=eta_dt.year + 1)
    elif eta_dt > reference_time + timedelta(days=183):
        eta_dt = eta_dt.replace(year=eta_dt.year - 1)
    return eta_dt


def extract_eta_records(raw_files: list[Path]) -> tuple[list[StaticEtaRecord], dict[str, int]]:
    records: list[StaticEtaRecord] = []
    stats = {
        "ship_static_messages": 0,
        "usable_eta_messages": 0,
        "hamburg_like_eta_messages": 0,
    }

    for path in raw_files:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                payload = get_payload(record)
                if payload.get("MessageType") != "ShipStaticData":
                    continue

                stats["ship_static_messages"] += 1
                metadata = get_metadata(payload)
                body = get_message_body(payload)
                mmsi = metadata.get("MMSI") or body.get("UserID")
                if mmsi in (None, ""):
                    continue

                recorded_at = parse_aisstream_time(metadata.get("time_utc")) or parse_aisstream_time(
                    record.get("received_at_utc")
                )
                if recorded_at is None:
                    continue

                eta_dt = parse_eta(body.get("Eta"), recorded_at)
                if eta_dt is None:
                    continue

                destination = str(body.get("Destination") or "").strip()
                is_hamburg = destination_mentions_hamburg(destination)
                stats["usable_eta_messages"] += 1
                if is_hamburg:
                    stats["hamburg_like_eta_messages"] += 1
                records.append(
                    StaticEtaRecord(
                        mmsi=str(mmsi),
                        recorded_at_utc=recorded_at,
                        eta_utc=eta_dt,
                        destination=destination,
                        hamburg_like_destination=is_hamburg,
                    )
                )
    return records, stats


def detect_eta_mismatch_anomalies(
    events: list[dict[str, Any]],
    eta_records: list[StaticEtaRecord],
    vessel_types: dict[str, str],
    vessel_keys: dict[str, str],
    *,
    max_eta_age_hours: float,
    max_eta_horizon_hours: float,
    mismatch_threshold_hours: float,
) -> tuple[list[dict[str, Any]], int, int]:
    arrivals_by_mmsi: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in events:
        if event["event_type"] == "ARRIVAL_INFERRED":
            arrivals_by_mmsi[event["mmsi"]].append(event)

    eta_by_mmsi: dict[str, list[StaticEtaRecord]] = defaultdict(list)
    max_horizon = timedelta(hours=max_eta_horizon_hours)
    plausible_hamburg_eta_count = 0
    for record in eta_records:
        eta_horizon = abs(record.eta_utc - record.recorded_at_utc)
        if record.hamburg_like_destination and eta_horizon <= max_horizon:
            plausible_hamburg_eta_count += 1
            eta_by_mmsi[record.mmsi].append(record)
    for records in eta_by_mmsi.values():
        records.sort(key=lambda item: item.recorded_at_utc)

    anomalies: list[dict[str, Any]] = []
    matched_pairs = 0
    max_age = timedelta(hours=max_eta_age_hours)

    for mmsi, arrivals in arrivals_by_mmsi.items():
        records = eta_by_mmsi.get(mmsi, [])
        if not records:
            continue
        for arrival in arrivals:
            arrival_dt = arrival["start_dt_utc"]
            candidates = [
                record
                for record in records
                if record.recorded_at_utc <= arrival_dt
                and arrival_dt - record.recorded_at_utc <= max_age
            ]
            if not candidates:
                continue

            matched_pairs += 1
            eta_record = candidates[-1]
            diff_hours = abs((arrival_dt - eta_record.eta_utc).total_seconds()) / 3600
            if diff_hours <= mismatch_threshold_hours:
                continue

            severity = "high" if diff_hours >= 24 else "medium" if diff_hours >= 12 else "low"
            anomalies.append(
                {
                    "anomaly_type": "ETA_ACTUAL_ARRIVAL_MISMATCH",
                    "method": "deterministic threshold",
                    "severity": severity,
                    "vessel_key": vessel_keys.get(mmsi, "VESSEL_UNKNOWN"),
                    "vessel_type": vessel_types.get(mmsi, "Unknown / not reported"),
                    "start_time_utc": eta_record.recorded_at_utc.isoformat(),
                    "end_time_utc": arrival["start_time_utc"],
                    "duration_minutes": round(diff_hours * 60, 2),
                    "observed_value": f"{diff_hours:.2f} hours ETA-vs-arrival difference",
                    "expected_baseline": (
                        "When destination appears Hamburg-like, broadcast ETA should be "
                        "reasonably close to reconstructed bounding-box arrival."
                    ),
                    "threshold": f"> {mismatch_threshold_hours} hours",
                    "score": round(diff_hours, 2),
                    "confidence": "low",
                    "evidence": (
                        f"Broadcast ETA {eta_record.eta_utc.isoformat()} differed from "
                        f"reconstructed arrival {arrival['start_time_utc']} by {diff_hours:.2f} hours. "
                        "AIS ETA is self-reported, so this is a data-quality/prediction baseline flag."
                    ),
                    "scope_note": "Operational pattern flag only; not a claim of wrongdoing.",
                }
            )

    return anomalies, matched_pairs, plausible_hamburg_eta_count


def assign_anomaly_ids(anomalies: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = sorted(
        anomalies,
        key=lambda row: (
            row["anomaly_type"],
            row["start_time_utc"],
            row["vessel_key"],
            str(row["observed_value"]),
        ),
    )
    for index, row in enumerate(ordered, start=1):
        row["anomaly_id"] = f"ANOM_{index:05d}"
    return ordered


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def anomaly_summary_rows(anomalies: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counts = Counter((row["anomaly_type"], row["method"], row["severity"]) for row in anomalies)
    rows = [
        {
            "anomaly_type": anomaly_type,
            "method": method,
            "severity": severity,
            "count": count,
        }
        for (anomaly_type, method, severity), count in sorted(counts.items())
    ]
    return rows


def plot_anomaly_counts(anomalies: list[dict[str, Any]], output_stem: Path) -> None:
    counts = Counter(row["anomaly_type"] for row in anomalies)
    labels = list(counts.keys())
    values = [counts[label] for label in labels]

    fig, ax = plt.subplots(figsize=(11, 5.5))
    bars = ax.barh(labels, values, color="#3f7f93")
    ax.set_title("Stage 4 operational pattern flags by anomaly type", pad=12)
    ax.set_xlabel("Flagged records")
    ax.set_ylabel("")
    ax.grid(axis="x", alpha=0.25)
    ax.bar_label(bars, padding=4)
    fig.tight_layout()

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_stem.with_suffix(".png"), dpi=160)
    fig.savefig(output_stem.with_suffix(".svg"))
    plt.close(fig)


def format_table(rows: list[dict[str, Any]], columns: list[str], limit: int | None = None) -> list[str]:
    selected = rows[:limit] if limit else rows
    if not selected:
        return ["No rows."]

    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in selected:
        lines.append("| " + " | ".join(str(row.get(column, "")) for column in columns) + " |")
    return lines


def select_balanced_examples(anomalies: list[dict[str, Any]], per_type: int = 3) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    severity_rank = {"high": 0, "medium": 1, "low": 2}
    for anomaly_type in sorted({row["anomaly_type"] for row in anomalies}):
        rows = [row for row in anomalies if row["anomaly_type"] == anomaly_type]
        rows.sort(
            key=lambda row: (
                severity_rank.get(row["severity"], 3),
                -float(row["duration_minutes"]) if isinstance(row["duration_minutes"], (int, float)) else 0,
            )
        )
        examples.extend(rows[:per_type])
    return examples


def build_report(
    *,
    output_path: Path,
    anomalies: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
    baseline_rows: list[dict[str, Any]],
    eta_stats: dict[str, int],
    eta_matched_pairs: int,
    plausible_hamburg_eta_count: int,
    event_count: int,
    stationary_count: int,
    raw_file_count: int,
    chart_prefix: str,
) -> None:
    top_examples = select_balanced_examples(anomalies)

    lines: list[str] = [
        "# Stage 4: Rule-Based and Statistical Anomaly Detection",
        "",
        "This stage applies the same explainable-validation mindset as a rule-based invoice anomaly project, but the records are reconstructed vessel movement events instead of invoice lines.",
        "",
        "The scope is **operational pattern flagging for portfolio/demonstration purposes**. These flags are not claims of wrongdoing, and this project does not attempt sanctions monitoring, illicit-activity detection, or surveillance of specific named vessels.",
        "",
        "## Conceptual Bridge",
        "",
        "In your thesis, `expected` meant the billing behavior allowed by business rules: valid rates, valid charge combinations, and internally consistent invoice records. Here, `expected` means movement behavior derived from the observed AIS distribution and simple maritime context: how long similar self-reported vessel types usually wait, how long berth-like dwell usually lasts, and whether low-speed movement is consistent with location and AIS navigational status.",
        "",
        "That distinction matters: we are not hard-coding arbitrary claims such as `all waits over 30 minutes are bad`. We first build baselines from the real Stage 2/3 data, then flag records that sit outside those baselines.",
        "",
        "## Rules Implemented",
        "",
        "| Anomaly type | Method | Why this method fits |",
        "| --- | --- | --- |",
        "| `LONG_ANCHORAGE_WAIT_BY_TYPE` | IQR outlier by AIS vessel type, falling back to global baseline when type samples are small | Wait times are right-skewed, so IQR is more robust than z-score. |",
        "| `LONG_BERTH_DWELL_BY_TYPE` | IQR outlier by AIS vessel type, falling back to global baseline when type samples are small | Berth-like dwell also has a long tail; IQR keeps a few huge dwell episodes from defining normal. |",
        "| `OPEN_WATER_LOW_SPEED_WITH_TRANSIT_STATUS` | Deterministic rule | This is an explainable consistency rule: low speed outside the berth proxy is less expected when AIS status does not report anchor/moored/restricted. |",
        "| `ETA_ACTUAL_ARRIVAL_MISMATCH` | Deterministic threshold on plausible short-horizon Hamburg-like ETA records | AIS ETA is self-reported and sparse, so a clear hours-based difference is easier to audit than a learned model at this stage. |",
        "",
        "Tradeoff: we use simple geographic proxies and self-reported AIS type because we do not have official berth polygons, route plans, or port-call records. The alternative would be GIS-grade operational logic, which would be more accurate but unavailable for this portfolio project.",
        "",
        "## Data Used",
        "",
        f"- Stage 2 events read: {event_count}",
        f"- Stationary events considered: {stationary_count}",
        f"- Raw AIS files scanned: {raw_file_count}",
        f"- ShipStaticData messages scanned for ETA: {eta_stats['ship_static_messages']}",
        f"- Usable non-zero ETA messages: {eta_stats['usable_eta_messages']}",
        f"- Hamburg-like destination ETA messages: {eta_stats['hamburg_like_eta_messages']}",
        f"- Plausible short-horizon Hamburg ETA messages: {plausible_hamburg_eta_count}",
        f"- ETA records matched to reconstructed arrivals: {eta_matched_pairs}",
        "",
        "## Results",
        "",
    ]

    if anomalies:
        lines.extend(
            [
                f"![Anomaly counts]({chart_prefix}/anomaly_counts.png)",
                "",
                f"The detector flagged {len(anomalies)} operational pattern records. These are review cues, not confirmed operational problems.",
                "",
                "### Summary by Type",
                "",
            ]
        )
        lines.extend(format_table(summary_rows, ["anomaly_type", "method", "severity", "count"]))
        lines.extend(["", "### Example Flags", ""])
        lines.extend(
            format_table(
                top_examples,
                [
                    "anomaly_id",
                    "anomaly_type",
                    "severity",
                    "vessel_key",
                    "vessel_type",
                    "duration_minutes",
                    "threshold",
                    "evidence",
                ],
                limit=10,
            )
        )
    else:
        lines.extend(
            [
                "No anomalies were flagged in this window.",
                "",
                "That would still be a valid project outcome: a detector should be allowed to say the observed window did not violate its rules. Artificially manufacturing anomalies would make the project less credible.",
            ]
        )

    lines.extend(
        [
            "",
            "## Baseline Snapshot",
            "",
            "The full baseline table is saved to `data/processed/stage4/type_baselines.csv`.",
            "",
        ]
    )
    lines.extend(
        format_table(
            baseline_rows[:12],
            [
                "event_type",
                "vessel_type",
                "baseline_scope",
                "count",
                "median_minutes",
                "upper_threshold_minutes",
            ],
        )
    )

    lines.extend(
        [
            "",
            "## Main Caveats",
            "",
            "- AIS vessel type, destination, and ETA are self-reported and can be stale or blank.",
            "- Stage 2 berth and waiting events are reconstructed heuristics, not official Hamburg Port operational records.",
            "- Low-speed flags can include normal harbor maneuvering, service operations, or sparse-ping artifacts.",
            "- Because the collection is still not a continuous multi-week dataset, the baselines are useful for a portfolio demonstration but should not be treated as production thresholds.",
            "",
            "## Why This Is Presentable",
            "",
            "A small set of honest, explainable flags is stronger than a polished black-box anomaly score. A technical reviewer can see the rule, the threshold, the observed value, and the caveat in the same row.",
            "",
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 4 AIS movement anomaly detection.")
    parser.add_argument("--events", type=Path, default=Path("data/processed/stage2_events.csv"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/stage4"))
    parser.add_argument("--report", type=Path, default=Path("docs/stage4_anomaly_detection.md"))
    parser.add_argument("--min-type-sample", type=int, default=30)
    parser.add_argument("--low-speed-knots", type=float, default=0.5)
    parser.add_argument("--nearby-moving-speed-knots", type=float, default=5.0)
    parser.add_argument("--open-water-min-duration-min", type=float, default=12.0)
    parser.add_argument("--max-gap-min", type=float, default=5.0)
    parser.add_argument("--eta-max-age-hours", type=float, default=48.0)
    parser.add_argument("--eta-max-horizon-hours", type=float, default=72.0)
    parser.add_argument("--eta-mismatch-threshold-hours", type=float, default=6.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    events = read_events(args.events)
    raw_files = non_empty_raw_files(args.raw_dir)
    vessel_types = extract_vessel_types(raw_files)

    all_mmsis = {event["mmsi"] for event in events}
    vessel_keys = make_vessel_keys(all_mmsis | set(vessel_types.keys()))

    type_baselines, global_baselines, baseline_rows = build_duration_baselines(
        events,
        vessel_types,
        min_type_sample=args.min_type_sample,
    )

    anomalies: list[dict[str, Any]] = []
    anomalies.extend(
        detect_long_duration_anomalies(
            events,
            vessel_types,
            vessel_keys,
            type_baselines,
            global_baselines,
        )
    )
    anomalies.extend(
        detect_open_water_speed_drop_anomalies(
            raw_files,
            vessel_types,
            vessel_keys,
            low_speed_knots=args.low_speed_knots,
            nearby_moving_speed_knots=args.nearby_moving_speed_knots,
            min_duration_minutes=args.open_water_min_duration_min,
            max_gap_minutes=args.max_gap_min,
            lookback_minutes=15.0,
        )
    )

    eta_records, eta_stats = extract_eta_records(raw_files)
    eta_anomalies, eta_matched_pairs, plausible_hamburg_eta_count = detect_eta_mismatch_anomalies(
        events,
        eta_records,
        vessel_types,
        vessel_keys,
        max_eta_age_hours=args.eta_max_age_hours,
        max_eta_horizon_hours=args.eta_max_horizon_hours,
        mismatch_threshold_hours=args.eta_mismatch_threshold_hours,
    )
    anomalies.extend(eta_anomalies)
    anomalies = assign_anomaly_ids(anomalies)
    summary_rows = anomaly_summary_rows(anomalies)

    anomaly_fields = [
        "anomaly_id",
        "anomaly_type",
        "method",
        "severity",
        "vessel_key",
        "vessel_type",
        "start_time_utc",
        "end_time_utc",
        "duration_minutes",
        "observed_value",
        "expected_baseline",
        "threshold",
        "score",
        "confidence",
        "evidence",
        "scope_note",
    ]

    write_csv(args.output_dir / "anomalies.csv", anomalies, anomaly_fields)
    write_csv(
        args.output_dir / "anomaly_summary.csv",
        summary_rows,
        ["anomaly_type", "method", "severity", "count"],
    )
    write_csv(
        args.output_dir / "type_baselines.csv",
        baseline_rows,
        [
            "event_type",
            "vessel_type",
            "baseline_scope",
            "count",
            "q1_minutes",
            "median_minutes",
            "q3_minutes",
            "iqr_minutes",
            "upper_threshold_minutes",
        ],
    )

    if anomalies:
        plot_anomaly_counts(anomalies, args.output_dir / "anomaly_counts")

    stationary_count = sum(1 for event in events if event["event_type"] in STATIONARY_EVENT_TYPES)
    build_report(
        output_path=args.report,
        anomalies=anomalies,
        summary_rows=summary_rows,
        baseline_rows=baseline_rows,
        eta_stats=eta_stats,
        eta_matched_pairs=eta_matched_pairs,
        plausible_hamburg_eta_count=plausible_hamburg_eta_count,
        event_count=len(events),
        stationary_count=stationary_count,
        raw_file_count=len(raw_files),
        chart_prefix="../data/processed/stage4",
    )

    print("Stage 4 anomaly detection complete")
    print(f"  Events read: {len(events)}")
    print(f"  Stationary events considered: {stationary_count}")
    print(f"  Raw files scanned: {len(raw_files)}")
    print(f"  Flags written: {len(anomalies)}")
    for row in summary_rows:
        print(
            "  "
            f"{row['anomaly_type']} ({row['severity']}, {row['method']}): "
            f"{row['count']}"
        )
    print(f"  Output directory: {args.output_dir}")
    print(f"  Report: {args.report}")


if __name__ == "__main__":
    main()
