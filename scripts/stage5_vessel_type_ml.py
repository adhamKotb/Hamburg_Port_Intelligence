"""Stage 5 supervised ML: predict self-reported AIS vessel type from behavior.

The label is the AIS ShipStaticData `Type` field. The features are built from
movement and reconstructed events, not from vessel type, name, destination, ETA,
or other fields that would directly leak the label.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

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
from stage3_eda import ais_type_category, quantile


MPL_CACHE_DIR = Path("data/processed/.matplotlib-cache")
MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR.resolve()))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text


LOCAL_TZ = timezone(timedelta(hours=2), name="Europe/Berlin CEST")
POSITION_GAP_LIMIT = timedelta(minutes=30)
TURN_GAP_LIMIT = timedelta(minutes=15)


MOVEMENT_FEATURES = [
    "ping_count",
    "observation_hours",
    "active_days",
    "mean_sog",
    "std_sog",
    "median_sog",
    "p90_sog",
    "max_sog",
    "stationary_ping_share",
    "moving_ping_share",
    "fast_ping_share",
    "berth_proxy_ping_share",
    "anchor_status_share",
    "moored_status_share",
    "mean_abs_cog_change",
    "p90_abs_cog_change",
    "mean_abs_heading_change",
    "p90_abs_heading_change",
    "lat_range",
    "lon_range",
    "path_distance_km",
    "path_distance_per_observed_hour",
    "arrival_count",
    "departure_count",
    "waiting_event_count",
    "berth_event_count",
    "total_wait_minutes",
    "mean_wait_minutes",
    "max_wait_minutes",
    "total_berth_minutes",
    "mean_berth_minutes",
    "max_berth_minutes",
    "wait_to_berth_ratio",
    "stationary_event_count",
]

DRAUGHT_FEATURES = [
    "has_draught",
    "mean_draught",
    "max_draught",
]


def non_empty_raw_files(raw_dir: Path) -> list[Path]:
    return sorted(path for path in raw_dir.glob("aisstream_hamburg_*.jsonl") if path.stat().st_size > 0)


def safe_mean(values: list[float]) -> float:
    return statistics.mean(values) if values else 0.0


def safe_median(values: list[float]) -> float:
    return statistics.median(values) if values else 0.0


def safe_std(values: list[float]) -> float:
    return statistics.pstdev(values) if len(values) > 1 else 0.0


def safe_quantile(values: list[float], q: float) -> float:
    return quantile(values, q) if values else 0.0


def circular_difference_degrees(a: float, b: float) -> float:
    diff = abs(a - b) % 360
    return min(diff, 360 - diff)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius_km = 6371.0
    lat1_rad = math.radians(lat1)
    lat2_rad = math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon / 2) ** 2
    )
    return 2 * radius_km * math.asin(math.sqrt(a))


def read_events(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            row["duration_minutes"] = float(row["duration_minutes"])
            row["ping_count"] = int(row["ping_count"])
            rows.append(row)
    return rows


def extract_static_labels_and_draughts(raw_files: list[Path]) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    type_counts_by_mmsi: dict[str, Counter[int]] = defaultdict(Counter)
    draughts_by_mmsi: dict[str, list[float]] = defaultdict(list)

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

                try:
                    draught = float(body.get("MaximumStaticDraught", 0) or 0)
                except (TypeError, ValueError):
                    draught = 0.0
                if draught > 0:
                    draughts_by_mmsi[str(mmsi)].append(draught)

    labels: dict[str, str] = {}
    static_features: dict[str, dict[str, Any]] = {}
    for mmsi, counts in type_counts_by_mmsi.items():
        type_code = counts.most_common(1)[0][0]
        labels[mmsi] = ais_type_category(type_code)
        draught_values = draughts_by_mmsi.get(mmsi, [])
        static_features[mmsi] = {
            "has_draught": 1 if draught_values else 0,
            "mean_draught": round(safe_mean(draught_values), 3),
            "max_draught": round(max(draught_values), 3) if draught_values else 0.0,
        }

    return labels, static_features


def aggregate_event_features(events: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in events:
        grouped[event["mmsi"]].append(event)

    result: dict[str, dict[str, float]] = {}
    for mmsi, vessel_events in grouped.items():
        waits = [event["duration_minutes"] for event in vessel_events if event["event_type"] == "ANCHORAGE_WAITING"]
        berths = [event["duration_minutes"] for event in vessel_events if event["event_type"] == "BERTH"]
        total_wait = sum(waits)
        total_berth = sum(berths)

        result[mmsi] = {
            "arrival_count": sum(1 for event in vessel_events if event["event_type"] == "ARRIVAL_INFERRED"),
            "departure_count": sum(1 for event in vessel_events if event["event_type"] == "DEPARTURE_INFERRED"),
            "waiting_event_count": len(waits),
            "berth_event_count": len(berths),
            "total_wait_minutes": round(total_wait, 2),
            "mean_wait_minutes": round(safe_mean(waits), 2),
            "max_wait_minutes": round(max(waits), 2) if waits else 0.0,
            "total_berth_minutes": round(total_berth, 2),
            "mean_berth_minutes": round(safe_mean(berths), 2),
            "max_berth_minutes": round(max(berths), 2) if berths else 0.0,
            "wait_to_berth_ratio": round(total_wait / total_berth, 4) if total_berth > 0 else 0.0,
            "stationary_event_count": len(waits) + len(berths),
        }
    return result


def aggregate_ping_features(pings_by_mmsi: dict[str, list[Any]]) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}

    for mmsi, pings in pings_by_mmsi.items():
        if not pings:
            continue

        raw_sog_values = [float(ping.sog) for ping in pings if ping.sog is not None]
        # AIS speed values can contain transponder/sensor artifacts. We keep
        # the model focused on plausible port behavior instead of letting a
        # single impossible speed dominate max/p90 speed features.
        sog_values = [value for value in raw_sog_values if 0 <= value <= 60]
        cog_changes: list[float] = []
        heading_changes: list[float] = []
        path_distance = 0.0

        for previous, current in zip(pings, pings[1:]):
            gap = current.timestamp - previous.timestamp

            # Long gaps often cross file boundaries or collection breaks. We
            # do not use them for path/turn features because that would invent
            # movement while the receiver was offline.
            if gap <= POSITION_GAP_LIMIT:
                path_distance += haversine_km(previous.lat, previous.lon, current.lat, current.lon)

            if gap <= TURN_GAP_LIMIT:
                if previous.cog is not None and current.cog is not None:
                    cog_changes.append(circular_difference_degrees(float(previous.cog), float(current.cog)))
                if (
                    previous.true_heading is not None
                    and current.true_heading is not None
                    and 0 <= previous.true_heading <= 359
                    and 0 <= current.true_heading <= 359
                ):
                    heading_changes.append(
                        circular_difference_degrees(float(previous.true_heading), float(current.true_heading))
                    )

        first_seen = pings[0].timestamp
        last_seen = pings[-1].timestamp
        observation_hours = max(0.0, (last_seen - first_seen).total_seconds() / 3600)
        active_days = len({ping.timestamp.astimezone(LOCAL_TZ).date() for ping in pings})
        ping_count = len(pings)

        result[mmsi] = {
            "ping_count": ping_count,
            "observation_hours": round(observation_hours, 3),
            "active_days": active_days,
            "mean_sog": round(safe_mean(sog_values), 3),
            "std_sog": round(safe_std(sog_values), 3),
            "median_sog": round(safe_median(sog_values), 3),
            "p90_sog": round(safe_quantile(sog_values, 0.90), 3),
            "max_sog": round(max(sog_values), 3) if sog_values else 0.0,
            "stationary_ping_share": round(sum(1 for value in sog_values if value <= 0.5) / len(sog_values), 4)
            if sog_values
            else 0.0,
            "moving_ping_share": round(sum(1 for value in sog_values if value > 0.5) / len(sog_values), 4)
            if sog_values
            else 0.0,
            "fast_ping_share": round(sum(1 for value in sog_values if value >= 10.0) / len(sog_values), 4)
            if sog_values
            else 0.0,
            "berth_proxy_ping_share": round(
                sum(1 for ping in pings if in_berth_proxy(ping.lat, ping.lon)) / ping_count,
                4,
            ),
            "anchor_status_share": round(
                sum(1 for ping in pings if ping.nav_status in ANCHOR_OR_WAITING_STATUSES) / ping_count,
                4,
            ),
            "moored_status_share": round(sum(1 for ping in pings if ping.nav_status == MOORED_STATUS) / ping_count, 4),
            "mean_abs_cog_change": round(safe_mean(cog_changes), 3),
            "p90_abs_cog_change": round(safe_quantile(cog_changes, 0.90), 3),
            "mean_abs_heading_change": round(safe_mean(heading_changes), 3),
            "p90_abs_heading_change": round(safe_quantile(heading_changes, 0.90), 3),
            "lat_range": round(max(ping.lat for ping in pings) - min(ping.lat for ping in pings), 6),
            "lon_range": round(max(ping.lon for ping in pings) - min(ping.lon for ping in pings), 6),
            "path_distance_km": round(path_distance, 3),
            "path_distance_per_observed_hour": round(path_distance / observation_hours, 3)
            if observation_hours > 0
            else 0.0,
        }

    return result


def build_feature_rows(
    *,
    raw_files: list[Path],
    events: list[dict[str, Any]],
    min_pings: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    labels, static_features = extract_static_labels_and_draughts(raw_files)
    pings_by_mmsi = load_position_pings(raw_files)
    ping_features = aggregate_ping_features(pings_by_mmsi)
    event_features = aggregate_event_features(events)

    rows: list[dict[str, Any]] = []
    dropped = Counter()
    for mmsi, label in labels.items():
        if label == "Unknown / not reported":
            dropped["unknown_label"] += 1
            continue
        if mmsi not in ping_features:
            dropped["no_position_pings"] += 1
            continue
        if ping_features[mmsi]["ping_count"] < min_pings:
            dropped["too_few_pings"] += 1
            continue

        row: dict[str, Any] = {
            "mmsi": mmsi,
            "reported_vessel_type": label,
        }
        row.update(ping_features[mmsi])
        row.update({feature: 0.0 for feature in MOVEMENT_FEATURES if feature not in row})
        row.update(event_features.get(mmsi, {}))
        row.update({feature: 0.0 for feature in MOVEMENT_FEATURES if feature not in row})
        row.update(static_features.get(mmsi, {"has_draught": 0, "mean_draught": 0.0, "max_draught": 0.0}))
        rows.append(row)

    return rows, dict(dropped)


def filter_model_rows(
    rows: list[dict[str, Any]],
    min_class_count: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    counts = Counter(row["reported_vessel_type"] for row in rows)
    model_rows = [row for row in rows if counts[row["reported_vessel_type"]] >= min_class_count]
    excluded_rows = [
        {
            "reported_vessel_type": label,
            "vessel_count": count,
            "reason": f"fewer than min_class_count={min_class_count}",
        }
        for label, count in sorted(counts.items())
        if count < min_class_count
    ]
    return model_rows, excluded_rows


def matrix_from_rows(rows: list[dict[str, Any]], feature_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    x = np.array([[float(row[feature]) for feature in feature_names] for row in rows], dtype=float)
    y = np.array([row["reported_vessel_type"] for row in rows])
    return x, y


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, float]]:
    report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    rows: list[dict[str, Any]] = []
    for label in labels:
        metrics = report[label]
        rows.append(
            {
                "reported_vessel_type": label,
                "precision": round(metrics["precision"], 4),
                "recall": round(metrics["recall"], 4),
                "f1_score": round(metrics["f1-score"], 4),
                "support": int(metrics["support"]),
            }
        )

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    confusion_rows: list[dict[str, Any]] = []
    for actual_index, actual_label in enumerate(labels):
        row = {"actual": actual_label}
        for predicted_index, predicted_label in enumerate(labels):
            row[f"predicted_{predicted_label}"] = int(cm[actual_index][predicted_index])
        confusion_rows.append(row)

    summary = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
    }
    return rows, confusion_rows, summary


def train_and_evaluate(
    *,
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    feature_names: list[str],
    labels: list[str],
    model_name: str,
    model: Any,
) -> dict[str, Any]:
    x_train, y_train = matrix_from_rows(train_rows, feature_names)
    x_test, y_test = matrix_from_rows(test_rows, feature_names)
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)

    probabilities = model.predict_proba(x_test) if hasattr(model, "predict_proba") else None
    class_metrics, confusion_rows, summary = evaluate_predictions(y_test, y_pred, labels)
    return {
        "model_name": model_name,
        "model": model,
        "feature_names": feature_names,
        "x_test": x_test,
        "y_test": y_test,
        "y_pred": y_pred,
        "probabilities": probabilities,
        "class_metrics": class_metrics,
        "confusion_rows": confusion_rows,
        "summary": summary,
    }


def disagreement_hypothesis(row: dict[str, Any], predicted_type: str) -> str:
    true_type = row["reported_vessel_type"]
    stationary_share = float(row["stationary_ping_share"])
    fast_share = float(row["fast_ping_share"])
    total_berth = float(row["total_berth_minutes"])
    total_wait = float(row["total_wait_minutes"])
    max_sog = float(row["max_sog"])

    if stationary_share >= 0.7 or total_berth + total_wait >= 180:
        return (
            f"Mostly stationary behavior in this collection window may make reported {true_type} "
            f"look like {predicted_type}; this is likely a window/feature limitation unless repeated."
        )
    if fast_share >= 0.2 or max_sog >= 15:
        return (
            f"High-speed movement made the vessel behavior resemble {predicted_type}. "
            f"This may be real operational behavior rather than a bad AIS type label."
        )
    if true_type in {"Cargo", "Tanker"} and predicted_type in {"Cargo", "Tanker", "Other ship"}:
        return (
            "Cargo/tanker/other-ship classes can overlap in port approach behavior; "
            "draught and longer route context may be needed to separate them."
        )
    if true_type in {"Tug", "Dredging / underwater ops", "Special craft"} or predicted_type in {
        "Tug",
        "Dredging / underwater ops",
        "Special craft",
    }:
        return (
            "Service-vessel behavior is diverse and can be hard to separate from short local movements "
            "using only speed, dwell, and turn features."
        )
    return (
        "The feature profile is ambiguous in this short real-data window; treat this as a model limitation "
        "rather than evidence of a wrong AIS report."
    )


def build_disagreement_rows(
    *,
    test_rows: list[dict[str, Any]],
    evaluation: dict[str, Any],
) -> list[dict[str, Any]]:
    model = evaluation["model"]
    y_pred = evaluation["y_pred"]
    probabilities = evaluation["probabilities"]
    classes = list(model.classes_) if hasattr(model, "classes_") else []
    disagreements: list[dict[str, Any]] = []

    for index, row in enumerate(test_rows):
        actual = row["reported_vessel_type"]
        predicted = str(y_pred[index])
        if actual == predicted:
            continue

        confidence = 0.0
        if probabilities is not None and predicted in classes:
            confidence = float(probabilities[index][classes.index(predicted)])

        disagreements.append(
            {
                "vessel_key": f"TEST_VESSEL_{index + 1:04d}",
                "reported_vessel_type": actual,
                "predicted_vessel_type": predicted,
                "prediction_confidence": round(confidence, 4),
                "ping_count": int(row["ping_count"]),
                "observation_hours": row["observation_hours"],
                "mean_sog": row["mean_sog"],
                "max_sog": row["max_sog"],
                "stationary_ping_share": row["stationary_ping_share"],
                "total_wait_minutes": row["total_wait_minutes"],
                "total_berth_minutes": row["total_berth_minutes"],
                "hypothesis": disagreement_hypothesis(row, predicted),
            }
        )

    disagreements.sort(key=lambda item: item["prediction_confidence"], reverse=True)
    return disagreements


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_bar_chart(
    rows: list[dict[str, Any]],
    *,
    label_column: str,
    value_column: str,
    title: str,
    xlabel: str,
    output_stem: Path,
) -> None:
    labels = [str(row[label_column]) for row in rows]
    values = [float(row[value_column]) for row in rows]
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    bars = ax.barh(labels, values, color="#3f7f93")
    ax.set_title(title, pad=12)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", alpha=0.25)
    ax.bar_label(bars, padding=4)
    fig.tight_layout()
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_stem.with_suffix(".png"), dpi=160)
    fig.savefig(output_stem.with_suffix(".svg"))
    plt.close(fig)


def save_confusion_matrix_chart(confusion_rows: list[dict[str, Any]], labels: list[str], output_stem: Path) -> None:
    matrix = np.array(
        [[int(row[f"predicted_{predicted_label}"]) for predicted_label in labels] for row in confusion_rows]
    )
    fig, ax = plt.subplots(figsize=(8.5, 7.2))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_title("Decision tree confusion matrix, movement-only features", pad=12)
    ax.set_xlabel("Predicted vessel type")
    ax.set_ylabel("Reported vessel type")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    for row_index in range(matrix.shape[0]):
        for col_index in range(matrix.shape[1]):
            ax.text(col_index, row_index, str(matrix[row_index, col_index]), ha="center", va="center")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_stem.with_suffix(".png"), dpi=160)
    fig.savefig(output_stem.with_suffix(".svg"))
    plt.close(fig)


def save_feature_importance_chart(model: Any, feature_names: list[str], output_stem: Path) -> list[dict[str, Any]]:
    importances = getattr(model, "feature_importances_", np.zeros(len(feature_names)))
    rows = [
        {"feature": feature, "importance": round(float(importance), 6)}
        for feature, importance in zip(feature_names, importances)
    ]
    rows.sort(key=lambda item: item["importance"], reverse=True)
    top_rows = rows[:12]
    save_bar_chart(
        list(reversed(top_rows)),
        label_column="feature",
        value_column="importance",
        title="Top movement-only decision tree feature importances",
        xlabel="Importance",
        output_stem=output_stem,
    )
    return rows


def markdown_table(rows: list[dict[str, Any]], columns: list[str], limit: int | None = None) -> list[str]:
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


def build_report(
    *,
    output_path: Path,
    all_rows: list[dict[str, Any]],
    model_rows: list[dict[str, Any]],
    excluded_classes: list[dict[str, Any]],
    dropped_counts: dict[str, int],
    label_distribution: list[dict[str, Any]],
    model_comparison: list[dict[str, Any]],
    primary_class_metrics: list[dict[str, Any]],
    disagreements: list[dict[str, Any]],
    disagreement_model_name: str,
    tree_rules: str,
) -> None:
    lines: list[str] = [
        "# Stage 5: Supervised Vessel-Type Classification from Behavior",
        "",
        "This is the first genuinely supervised ML stage in the project. The label is the self-reported AIS vessel type from `ShipStaticData`; the features are movement and event behavior reconstructed from AIS pings.",
        "",
        "## Why This Is Supervised",
        "",
        "Stage 4 anomaly detection did not have a ground-truth label saying `this event is anomalous`, so we had to define expected behavior with rules and statistics. Stage 5 is different: each vessel can report an AIS type such as Cargo, Tanker, Passenger, or Tug. That self-reported type is imperfect, but it is a real existing label. We are not inventing ground truth; we are testing whether behavior alone can predict the reported type.",
        "",
        "The interview version: anomaly detection asks `does this behavior violate an expected pattern?`; supervised classification asks `given labeled examples, can behavior predict the label on vessels the model has not seen before?`",
        "",
        "## Feature Design",
        "",
        "| Feature family | Examples | Why it can help |",
        "| --- | --- | --- |",
        "| Speed profile | mean/max/p90 speed, stationary share, fast share | Passenger and service craft often have different speed rhythms than cargo/tanker port calls. |",
        "| Course/heading stability | average and p90 course/heading changes | Tug/service vessels may maneuver more; cargo/tanker tracks can be steadier during approach. |",
        "| Spatial coverage | lat/lon range, path distance, berth-proxy share | Local harbor traffic and deep-sea calls occupy the capture box differently. |",
        "| Reconstructed dwell behavior | waiting count, berth count, total/mean/max dwell | Cargo/tanker/other ship calls can show different waiting and berth-like dwell patterns. |",
        "| Draught comparison only | has/mean/max draught | Draught is physically meaningful but strongly correlated with vessel type, so it is reported separately from the movement-only model. |",
        "",
        "We do not include MMSI, vessel name, AIS type code, destination, ETA, or dimensions as model features. Those would either directly identify the vessel/type or make the problem less about behavior.",
        "",
        "## Split Strategy",
        "",
        "The split is per vessel, not per ping or per event. A per-ping split would leak the same vessel into both train and test, letting the model memorize that vessel's repeated behavior. One row per vessel keeps the evaluation closer to the real question: can behavior generalize to vessels not seen during training?",
        "",
        "## Data Used",
        "",
        f"- Vessels with usable labels and enough pings before class filtering: {len(all_rows)}",
        f"- Vessels used for model training/evaluation after class filtering: {len(model_rows)}",
        f"- Dropped during feature build: {dropped_counts}",
        "",
        "### Label Distribution Used",
        "",
    ]
    lines.extend(markdown_table(label_distribution, ["reported_vessel_type", "vessel_count"]))

    if excluded_classes:
        lines.extend(["", "### Classes Excluded From Modeling", ""])
        lines.extend(markdown_table(excluded_classes, ["reported_vessel_type", "vessel_count", "reason"]))

    lines.extend(
        [
            "",
            "## Model Results",
            "",
            "The primary model is a shallow decision tree using movement-only features. A random forest is included only as a comparison point, and a movement-plus-draught decision tree is reported to show the draught tradeoff.",
            "",
        ]
    )
    lines.extend(markdown_table(model_comparison, ["model_name", "feature_set", "accuracy", "balanced_accuracy"]))
    lines.extend(
        [
            "",
            "### Per-Class Metrics: Movement-Only Decision Tree",
            "",
            "Per-class metrics matter because the data is imbalanced. Overall accuracy can look acceptable while the model performs poorly on smaller classes.",
            "",
        ]
    )
    lines.extend(
        markdown_table(
            primary_class_metrics,
            ["reported_vessel_type", "precision", "recall", "f1_score", "support"],
        )
    )

    lines.extend(
        [
            "",
            "![Movement-only confusion matrix](../data/processed/stage5/confusion_matrix_movement_tree.png)",
            "",
            "![Movement-only feature importances](../data/processed/stage5/feature_importance_movement_tree.png)",
            "",
            "## Disagreements",
            "",
            f"Disagreements below use `{disagreement_model_name}`, the better-performing movement-only model in this run. A disagreement is where the behavior-based prediction differs from the vessel's self-reported AIS type. These are not claims that the AIS type is wrong. They are prompts for interpretation: unusual behavior, weak features, short collection windows, or noisy/self-reported labels can all produce disagreement.",
            "",
        ]
    )
    lines.extend(
        markdown_table(
            disagreements,
            [
                "vessel_key",
                "reported_vessel_type",
                "predicted_vessel_type",
                "prediction_confidence",
                "ping_count",
                "stationary_ping_share",
                "max_sog",
                "hypothesis",
            ],
            limit=12,
        )
    )

    lines.extend(
        [
            "",
            "## Interpretable Tree Rules",
            "",
            "The movement-only decision tree is intentionally shallow so the first model can be explained in an interview.",
            "",
            "```text",
            tree_rules,
            "```",
            "",
            "## Narrative Connection",
            "",
            "Your thesis found invoice data anomalies with deterministic rules. Stage 4 echoed that approach on vessel movement. Stage 5 adds a different kind of disagreement: a model learns from real labels, then highlights cases where behavior suggests a different vessel type than the AIS report. The important distinction is that the model is supervised because the label already exists.",
            "",
            "## Caveats",
            "",
            "- AIS vessel type is self-reported, so it is a practical label, not a perfect registry truth.",
            "- Rare vessel categories were excluded from model evaluation because there were too few examples to split honestly.",
            "- Features are built from our observed collection windows, so a vessel caught mostly stationary can look unlike its normal operating profile.",
            "- Draught improves physical separability but can make the task less purely behavioral, so the report separates movement-only and movement-plus-draught results.",
            "",
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 5 vessel-type classifier from AIS behavior.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--events", type=Path, default=Path("data/processed/stage2_events.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/stage5"))
    parser.add_argument("--report", type=Path, default=Path("docs/stage5_vessel_type_ml.md"))
    parser.add_argument("--min-pings", type=int, default=10)
    parser.add_argument("--min-class-count", type=int, default=25)
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_files = non_empty_raw_files(args.raw_dir)
    events = read_events(args.events)
    all_rows, dropped_counts = build_feature_rows(raw_files=raw_files, events=events, min_pings=args.min_pings)
    model_rows, excluded_classes = filter_model_rows(all_rows, args.min_class_count)

    if len(Counter(row["reported_vessel_type"] for row in model_rows)) < 2:
        raise SystemExit("Not enough labeled classes after filtering to train a classifier.")

    label_counts = Counter(row["reported_vessel_type"] for row in model_rows)
    labels = sorted(label_counts)
    label_distribution = [
        {"reported_vessel_type": label, "vessel_count": label_counts[label]} for label in labels
    ]

    train_rows, test_rows = train_test_split(
        model_rows,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=[row["reported_vessel_type"] for row in model_rows],
    )

    movement_tree = DecisionTreeClassifier(
        max_depth=5,
        min_samples_leaf=6,
        class_weight="balanced",
        random_state=args.random_state,
    )
    movement_forest = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=4,
        class_weight="balanced",
        random_state=args.random_state,
    )
    draught_tree = DecisionTreeClassifier(
        max_depth=5,
        min_samples_leaf=6,
        class_weight="balanced",
        random_state=args.random_state,
    )

    movement_eval = train_and_evaluate(
        train_rows=train_rows,
        test_rows=test_rows,
        feature_names=MOVEMENT_FEATURES,
        labels=labels,
        model_name="decision_tree_movement_only",
        model=movement_tree,
    )
    forest_eval = train_and_evaluate(
        train_rows=train_rows,
        test_rows=test_rows,
        feature_names=MOVEMENT_FEATURES,
        labels=labels,
        model_name="random_forest_movement_only",
        model=movement_forest,
    )
    draught_eval = train_and_evaluate(
        train_rows=train_rows,
        test_rows=test_rows,
        feature_names=MOVEMENT_FEATURES + DRAUGHT_FEATURES,
        labels=labels,
        model_name="decision_tree_movement_plus_draught",
        model=draught_tree,
    )

    model_comparison = [
        {
            "model_name": movement_eval["model_name"],
            "feature_set": "movement_only",
            **movement_eval["summary"],
        },
        {
            "model_name": forest_eval["model_name"],
            "feature_set": "movement_only",
            **forest_eval["summary"],
        },
        {
            "model_name": draught_eval["model_name"],
            "feature_set": "movement_plus_draught",
            **draught_eval["summary"],
        },
    ]

    output_dir = args.output_dir
    write_csv(output_dir / "vessel_behavior_features.csv", all_rows)
    write_csv(output_dir / "model_training_features.csv", model_rows)
    write_csv(output_dir / "label_distribution.csv", label_distribution)
    write_csv(output_dir / "excluded_classes.csv", excluded_classes, ["reported_vessel_type", "vessel_count", "reason"])
    write_csv(output_dir / "model_comparison.csv", model_comparison)
    write_csv(output_dir / "classification_report_movement_tree.csv", movement_eval["class_metrics"])
    write_csv(
        output_dir / "confusion_matrix_movement_tree.csv",
        movement_eval["confusion_rows"],
        ["actual"] + [f"predicted_{label}" for label in labels],
    )
    write_csv(output_dir / "classification_report_movement_forest.csv", forest_eval["class_metrics"])
    write_csv(output_dir / "classification_report_movement_plus_draught_tree.csv", draught_eval["class_metrics"])

    feature_importances = save_feature_importance_chart(
        movement_eval["model"],
        MOVEMENT_FEATURES,
        output_dir / "feature_importance_movement_tree",
    )
    write_csv(output_dir / "feature_importance_movement_tree.csv", feature_importances)
    save_confusion_matrix_chart(
        movement_eval["confusion_rows"],
        labels,
        output_dir / "confusion_matrix_movement_tree",
    )
    save_bar_chart(
        list(reversed(label_distribution)),
        label_column="reported_vessel_type",
        value_column="vessel_count",
        title="Stage 5 labeled vessels used for modeling",
        xlabel="Vessel count",
        output_stem=output_dir / "label_distribution",
    )

    tree_disagreements = build_disagreement_rows(test_rows=test_rows, evaluation=movement_eval)
    disagreement_eval = (
        forest_eval
        if forest_eval["summary"]["balanced_accuracy"] > movement_eval["summary"]["balanced_accuracy"]
        else movement_eval
    )
    disagreements = build_disagreement_rows(test_rows=test_rows, evaluation=disagreement_eval)
    write_csv(output_dir / "disagreements_movement_tree.csv", tree_disagreements)
    write_csv(output_dir / "disagreements_best_movement_model.csv", disagreements)

    tree_rules = export_text(movement_eval["model"], feature_names=MOVEMENT_FEATURES, decimals=2)
    (output_dir / "movement_tree_rules.txt").write_text(tree_rules, encoding="utf-8")

    build_report(
        output_path=args.report,
        all_rows=all_rows,
        model_rows=model_rows,
        excluded_classes=excluded_classes,
        dropped_counts=dropped_counts,
        label_distribution=label_distribution,
        model_comparison=model_comparison,
        primary_class_metrics=movement_eval["class_metrics"],
        disagreements=disagreements,
        disagreement_model_name=disagreement_eval["model_name"],
        tree_rules=tree_rules,
    )

    print("Stage 5 vessel-type ML complete")
    print(f"  Raw files scanned: {len(raw_files)}")
    print(f"  Usable labeled vessels before class filtering: {len(all_rows)}")
    print(f"  Vessels used for modeling: {len(model_rows)}")
    print(f"  Train vessels: {len(train_rows)}")
    print(f"  Test vessels: {len(test_rows)}")
    print("  Model comparison:")
    for row in model_comparison:
        print(
            f"    {row['model_name']} [{row['feature_set']}]: "
            f"accuracy={row['accuracy']}, balanced_accuracy={row['balanced_accuracy']}"
        )
    print(f"  Disagreement model: {disagreement_eval['model_name']}")
    print(f"  Best movement-model disagreements: {len(disagreements)}")
    print(f"  Output directory: {output_dir}")
    print(f"  Report: {args.report}")


if __name__ == "__main__":
    main()
