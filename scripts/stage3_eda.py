"""Stage 3 exploratory analysis for reconstructed Hamburg AIS events.

This script creates matplotlib charts, CSV summaries, and a Markdown report
from real Stage 2 event data.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


MPL_CACHE_DIR = Path("data/processed/.matplotlib-cache")
MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR.resolve()))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


# The captured data used in this stage is from June, when Hamburg is on CEST
# (UTC+2). A fixed offset keeps the script dependency-free on Windows, where
# the standard library may not have IANA tzdata installed.
LOCAL_TZ = timezone(timedelta(hours=2), name="Europe/Berlin CEST")
STATIONARY_EVENTS = {"ANCHORAGE_WAITING", "BERTH"}


def parse_dt(value: str) -> datetime:
    return datetime.fromisoformat(value)


def read_events(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            row["duration_minutes"] = float(row["duration_minutes"])
            row["ping_count"] = int(row["ping_count"])
            row["start_dt_utc"] = parse_dt(row["start_time_utc"])
            row["end_dt_utc"] = parse_dt(row["end_time_utc"])
            row["start_dt_local"] = row["start_dt_utc"].astimezone(LOCAL_TZ)
            rows.append(row)
    return rows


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


def ais_type_category(type_code: int | None) -> str:
    if type_code is None or type_code == 0:
        return "Unknown / not reported"
    if 20 <= type_code <= 29:
        return "Wing in ground"
    if type_code == 30:
        return "Fishing"
    if type_code in {31, 32}:
        return "Towing"
    if type_code == 33:
        return "Dredging / underwater ops"
    if type_code == 34:
        return "Diving ops"
    if type_code == 35:
        return "Military ops"
    if type_code == 36:
        return "Sailing"
    if type_code == 37:
        return "Pleasure craft"
    if 40 <= type_code <= 49:
        return "High-speed craft"
    if type_code == 50:
        return "Pilot vessel"
    if type_code == 52:
        return "Tug"
    if type_code == 53:
        return "Port tender"
    if 50 <= type_code <= 59:
        return "Special craft"
    if 60 <= type_code <= 69:
        return "Passenger"
    if 70 <= type_code <= 79:
        return "Cargo"
    if 80 <= type_code <= 89:
        return "Tanker"
    if 90 <= type_code <= 99:
        return "Other ship"
    return f"Type {type_code}"


def extract_vessel_types(raw_files: list[Path]) -> dict[str, str]:
    type_counts_by_mmsi: dict[str, Counter[int]] = defaultdict(Counter)
    for path in raw_files:
        if path.stat().st_size == 0:
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                payload = get_payload(record)
                if payload.get("MessageType") != "ShipStaticData":
                    continue
                metadata = get_metadata(payload)
                body = get_message_body(payload)
                mmsi = metadata.get("MMSI") or body.get("UserID")
                if mmsi in (None, ""):
                    continue
                try:
                    type_code = int(body.get("Type", 0) or 0)
                except (TypeError, ValueError):
                    type_code = 0
                type_counts_by_mmsi[str(mmsi)][type_code] += 1

    vessel_types: dict[str, str] = {}
    for mmsi, counts in type_counts_by_mmsi.items():
        type_code = counts.most_common(1)[0][0]
        vessel_types[mmsi] = ais_type_category(type_code)
    return vessel_types


def quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * q)))
    return ordered[index]


def describe(values: list[float]) -> dict[str, float]:
    if not values:
        return {
            "count": 0,
            "min": 0.0,
            "median": 0.0,
            "mean": 0.0,
            "p75": 0.0,
            "p90": 0.0,
            "max": 0.0,
        }
    return {
        "count": len(values),
        "min": min(values),
        "median": statistics.median(values),
        "mean": statistics.mean(values),
        "p75": quantile(values, 0.75),
        "p90": quantile(values, 0.90),
        "max": max(values),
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


def apply_chart_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#9aa5b1",
            "axes.labelcolor": "#1f2933",
            "axes.titlecolor": "#1f2933",
            "xtick.color": "#323f4b",
            "ytick.color": "#323f4b",
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 15,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "legend.frameon": False,
            "savefig.bbox": "tight",
            "savefig.dpi": 180,
        }
    )


def save_chart(fig: plt.Figure, path_stem: Path) -> None:
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path_stem.with_suffix(".png"))
    fig.savefig(path_stem.with_suffix(".svg"))
    plt.close(fig)


def duration_bins(values: list[float], width: int = 10) -> list[int]:
    upper = max(width, int((max(values) + width) // width) * width) if values else width
    return list(range(0, upper + width, width))


def plot_duration_histogram(
    path_stem: Path,
    *,
    title: str,
    subtitle: str,
    values: list[float],
    color: str,
) -> None:
    apply_chart_style()
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    bins = duration_bins(values, width=10)
    ax.hist(values, bins=bins, color=color, edgecolor="white", linewidth=0.8)

    stats = describe(values)
    median = stats["median"]
    p90 = stats["p90"]
    ax.axvline(median, color="#111827", linestyle="--", linewidth=1.6, label=f"Median: {median:.1f} min")
    ax.axvline(p90, color="#b91c1c", linestyle=":", linewidth=2.0, label=f"90th pct: {p90:.1f} min")

    ax.set_title(title, loc="left", pad=24)
    ax.text(0, 1.03, subtitle, transform=ax.transAxes, color="#52606d")
    ax.set_xlabel("Duration bucket (minutes)")
    ax.set_ylabel("Reconstructed event count")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="y", color="#e4e7eb", linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right")
    save_chart(fig, path_stem)


def plot_stationary_by_hour(
    path_stem: Path,
    *,
    waiting_by_hour: Counter[int],
    berth_by_hour: Counter[int],
) -> None:
    apply_chart_style()
    hours = list(range(24))
    waiting_values = [waiting_by_hour.get(hour, 0) for hour in hours]
    berth_values = [berth_by_hour.get(hour, 0) for hour in hours]

    fig, ax = plt.subplots(figsize=(11, 6.2))
    ax.bar(hours, waiting_values, color="#2563eb", label="Anchorage / waiting")
    ax.bar(hours, berth_values, bottom=waiting_values, color="#0f766e", label="Berth-like dwell")

    ax.set_title("Stationary events by local start hour", loc="left", pad=24)
    ax.text(
        0,
        1.03,
        "Europe/Berlin CEST; observed collection windows only, not a full-day baseline",
        transform=ax.transAxes,
        color="#52606d",
    )
    ax.set_xlabel("Local hour of day")
    ax.set_ylabel("Reconstructed stationary event count")
    ax.set_xticks(hours)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="y", color="#e4e7eb", linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left")
    save_chart(fig, path_stem)


def plot_stationary_by_vessel_type(
    path_stem: Path,
    *,
    waiting_by_type: Counter[str],
    berth_by_type: Counter[str],
    limit: int = 10,
) -> None:
    apply_chart_style()
    combined = waiting_by_type + berth_by_type
    labels = [label for label, _ in combined.most_common(limit)]
    waiting_values = [waiting_by_type.get(label, 0) for label in labels]
    berth_values = [berth_by_type.get(label, 0) for label in labels]
    positions = list(range(len(labels)))

    fig, ax = plt.subplots(figsize=(10.5, 6.8))
    ax.barh(positions, waiting_values, color="#2563eb", label="Anchorage / waiting")
    ax.barh(positions, berth_values, left=waiting_values, color="#0f766e", label="Berth-like dwell")
    ax.set_yticks(positions)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()

    ax.set_title("Stationary events by AIS vessel type category", loc="left", pad=24)
    ax.text(
        0,
        1.03,
        "AIS type is self-reported; unknown and broad categories are expected",
        transform=ax.transAxes,
        color="#52606d",
    )
    ax.set_xlabel("Reconstructed stationary event count")
    ax.set_ylabel("AIS vessel type category")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="x", color="#e4e7eb", linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right")
    save_chart(fig, path_stem)


def top_counter(counter: Counter[str], limit: int = 10) -> tuple[list[str], list[float]]:
    top = counter.most_common(limit)
    return [label for label, _ in top], [float(count) for _, count in top]


def coverage_summary(events: list[dict[str, Any]]) -> dict[str, Any]:
    starts = [row["start_dt_utc"] for row in events]
    local_dates = sorted({row["start_dt_local"].date().isoformat() for row in events})
    local_hours = sorted({row["start_dt_local"].hour for row in events})
    return {
        "min_utc": min(starts).isoformat() if starts else "",
        "max_utc": max(starts).isoformat() if starts else "",
        "local_dates": local_dates,
        "local_hours": local_hours,
        "local_date_count": len(local_dates),
        "local_hour_count": len(local_hours),
    }


def duration_stats_rows(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for event_type in ["ANCHORAGE_WAITING", "BERTH"]:
        values = [row["duration_minutes"] for row in events if row["event_type"] == event_type]
        stats = describe(values)
        rows.append(
            {
                "event_type": event_type,
                "event_count": int(stats["count"]),
                "min_minutes": round(stats["min"], 2),
                "median_minutes": round(stats["median"], 2),
                "mean_minutes": round(stats["mean"], 2),
                "p75_minutes": round(stats["p75"], 2),
                "p90_minutes": round(stats["p90"], 2),
                "max_minutes": round(stats["max"], 2),
            }
        )
    return rows


def build_report(
    *,
    output_path: Path,
    events: list[dict[str, Any]],
    vessel_types: dict[str, str],
    output_dir: Path,
    stats_rows: list[dict[str, Any]],
) -> None:
    waiting = [row for row in events if row["event_type"] == "ANCHORAGE_WAITING"]
    berth = [row for row in events if row["event_type"] == "BERTH"]
    stationary = [row for row in events if row["event_type"] in STATIONARY_EVENTS]
    coverage = coverage_summary(events)
    confidence_counts = Counter(row["confidence"] for row in stationary)
    vessel_type_known = sum(1 for row in stationary if vessel_types.get(row["mmsi"], "Unknown / not reported") != "Unknown / not reported")

    wait_stats = next(row for row in stats_rows if row["event_type"] == "ANCHORAGE_WAITING")
    berth_stats = next(row for row in stats_rows if row["event_type"] == "BERTH")
    dominant_type = Counter(
        vessel_types.get(row["mmsi"], "Unknown / not reported") for row in stationary
    ).most_common(1)[0]
    chart_prefix = os.path.relpath(output_dir, output_path.parent).replace("\\", "/")

    lines = [
        "# Stage 3: Exploratory Analysis of Reconstructed AIS Events",
        "",
        "This analysis uses reconstructed Stage 2 events from the real AISstream captures in `data/raw/`.",
        "It is exploratory only: no modeling, no anomaly scoring, and no claims beyond the observed collection windows.",
        "",
        "## Collection Coverage",
        "",
        f"- Event start range: `{coverage['min_utc']}` to `{coverage['max_utc']}`.",
        f"- Local collection dates represented in reconstructed events: {', '.join(coverage['local_dates'])}.",
        f"- Local start-hour buckets represented: {', '.join(str(hour) for hour in coverage['local_hours'])}.",
        "",
        "The dataset is not long enough for weekly pattern claims. It covers two weekend collection windows, not a full operating week.",
        "",
        "## Charts",
        "",
        "### Anchorage / Waiting Duration",
        "",
        f"![Anchorage wait duration distribution]({chart_prefix}/anchorage_wait_duration.png)",
        "",
        f"**Meaning:** We reconstructed {len(waiting)} anchorage/waiting-like episodes. The median wait episode was {wait_stats['median_minutes']} minutes, while the 90th percentile was {wait_stats['p90_minutes']} minutes. Most inferred waits are short, but the long right tail shows that some vessels or service craft stayed nearly stationary much longer within the observed windows.",
        "",
        "**Caveat:** These are low-speed AIS episodes outside the berth proxy, not official anchorage records. A long wait can also be caused by sparse pings or a vessel operating locally at very low speed.",
        "",
        "### Berth-like Dwell Duration",
        "",
        f"![Berth dwell duration distribution]({chart_prefix}/berth_dwell_duration.png)",
        "",
        f"**Meaning:** We reconstructed {len(berth)} berth-like dwell episodes. The median berth-like episode was {berth_stats['median_minutes']} minutes, with a 90th percentile of {berth_stats['p90_minutes']} minutes. Berth-like episodes are generally longer than waiting-like episodes, which is directionally sensible: vessels that are stopped inside the port proxy tend to remain stopped for longer.",
        "",
        "**Caveat:** This is not berth allocation data. The rough rectangle can include waterways, service areas, and repeatedly stationary harbor craft, so this should be read as `berth-like dwell`, not certified berth occupancy.",
        "",
        "### Stationary Events by Local Hour",
        "",
        f"![Stationary events by local hour]({chart_prefix}/stationary_events_by_hour.png)",
        "",
        "**Meaning:** The hour-of-day chart shows when reconstructed stationary episodes started during our observed windows, split into waiting-like and berth-like events. The concentration between local afternoon and evening mostly reflects when we collected data, not necessarily when Hamburg port activity is highest.",
        "",
        "**Caveat:** We do not have enough coverage to claim a daily pattern. Hours with zero events are mainly unobserved hours, not evidence that the port was inactive.",
        "",
        "### Stationary Events by Vessel Type",
        "",
        f"![Stationary events by vessel type]({chart_prefix}/stationary_events_by_vessel_type.png)",
        "",
        f"**Meaning:** The most common vessel-type category among stationary events was `{dominant_type[0]}` with {dominant_type[1]} events. This is a useful reminder that the dataset is not just large cargo ships; local passenger, tug, service, and other harbor traffic contribute heavily to reconstructed stationary behavior.",
        "",
        f"**Caveat:** Only {vessel_type_known} of {len(stationary)} stationary events had a non-unknown AIS type category, and AIS type is self-reported. The type breakdown is informative, but it is not a perfect registry of vessel classes.",
        "",
        "## Summary Tables",
        "",
        "- `duration_summary.csv`: wait and berth duration summary statistics.",
        "- `stationary_events_by_hour.csv`: stationary event counts by local hour.",
        "- `stationary_events_by_vessel_type.csv`: stationary event counts by AIS vessel type category.",
        "- Each chart is saved as both `.png` for easy sharing and `.svg` for scalable portfolio use.",
        "",
        "## Non-obvious Finding",
        "",
        "The non-obvious finding is how many stationary episodes are associated with small/service-vessel names and repeated short low-speed segments, not just obvious large cargo-port calls. That suggests our current heuristics are detecting local harbor operating behavior as much as deep-sea port-call behavior.",
        "",
        "## Main Limitation",
        "",
        "The largest limitation is collection coverage. We have real data, but it is not continuous across a full week, and Stage 2 berth detection uses a rough rectangle rather than official berth polygons. The charts are therefore credible exploratory evidence, not final operational metrics.",
        "",
        "## Why Honest Caveats Matter",
        "",
        "A technical audience will trust a chart more when it clearly says what the data can and cannot support. In this project, honest labels such as `proxy berth event`, `observed collection window`, and `AIS self-reported vessel type` are more credible than polished visuals that hide uncertainty.",
        "",
        "## Confidence Snapshot",
        "",
    ]
    for confidence, count in confidence_counts.most_common():
        lines.append(f"- {confidence}: {count} stationary events")
    lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create Stage 3 EDA charts and findings.")
    parser.add_argument("--events", type=Path, default=Path("data/processed/stage2_events.csv"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/stage3"))
    parser.add_argument("--report", type=Path, default=Path("docs/stage3_eda.md"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    events = read_events(args.events)
    raw_files = sorted(path for path in args.raw_dir.glob("aisstream_hamburg_*.jsonl") if path.stat().st_size > 0)
    vessel_types = extract_vessel_types(raw_files)

    for row in events:
        row["vessel_type_category"] = vessel_types.get(row["mmsi"], "Unknown / not reported")

    waiting_values = [
        row["duration_minutes"] for row in events if row["event_type"] == "ANCHORAGE_WAITING"
    ]
    berth_values = [row["duration_minutes"] for row in events if row["event_type"] == "BERTH"]
    stationary_events = [row for row in events if row["event_type"] in STATIONARY_EVENTS]

    stats_rows = duration_stats_rows(events)
    write_csv(args.output_dir / "duration_summary.csv", stats_rows)

    hour_counter = Counter(row["start_dt_local"].hour for row in stationary_events)
    hour_rows = [
        {"local_hour": hour, "stationary_event_count": hour_counter.get(hour, 0)}
        for hour in range(24)
    ]
    write_csv(args.output_dir / "stationary_events_by_hour.csv", hour_rows)

    type_counter = Counter(row["vessel_type_category"] for row in stationary_events)
    type_rows = [
        {"vessel_type_category": label, "stationary_event_count": count}
        for label, count in type_counter.most_common()
    ]
    write_csv(args.output_dir / "stationary_events_by_vessel_type.csv", type_rows)

    plot_duration_histogram(
        args.output_dir / "anchorage_wait_duration",
        title="Anchorage / waiting duration distribution",
        subtitle="Reconstructed AIS proxy events; low speed outside berth proxy",
        values=waiting_values,
        color="#2563eb",
    )
    plot_duration_histogram(
        args.output_dir / "berth_dwell_duration",
        title="Berth-like dwell duration distribution",
        subtitle="Reconstructed AIS proxy events; low speed inside rough berth rectangle",
        values=berth_values,
        color="#0f766e",
    )
    waiting_by_hour = Counter(
        row["start_dt_local"].hour for row in events if row["event_type"] == "ANCHORAGE_WAITING"
    )
    berth_by_hour = Counter(row["start_dt_local"].hour for row in events if row["event_type"] == "BERTH")
    plot_stationary_by_hour(
        args.output_dir / "stationary_events_by_hour",
        waiting_by_hour=waiting_by_hour,
        berth_by_hour=berth_by_hour,
    )
    waiting_by_type = Counter(
        row["vessel_type_category"] for row in events if row["event_type"] == "ANCHORAGE_WAITING"
    )
    berth_by_type = Counter(row["vessel_type_category"] for row in events if row["event_type"] == "BERTH")
    plot_stationary_by_vessel_type(
        args.output_dir / "stationary_events_by_vessel_type",
        waiting_by_type=waiting_by_type,
        berth_by_type=berth_by_type,
    )

    build_report(
        output_path=args.report,
        events=events,
        vessel_types=vessel_types,
        output_dir=args.output_dir,
        stats_rows=stats_rows,
    )

    print("Stage 3 EDA complete")
    print(f"  Events read: {len(events)}")
    print(f"  Stationary events: {len(stationary_events)}")
    print(f"  Anchorage/waiting events: {len(waiting_values)}")
    print(f"  Berth-like events: {len(berth_values)}")
    print(f"  Raw files scanned for vessel type: {len(raw_files)}")
    print(f"  Output directory: {args.output_dir}")
    print(f"  Report: {args.report}")


if __name__ == "__main__":
    main()
