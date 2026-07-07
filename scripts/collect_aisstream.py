"""Collect raw AISstream messages for the Hamburg port and Elbe approach.

This script intentionally does not reconstruct port events or clean the feed.
Stage 1 is about preserving the raw stream so later stages can inspect the
messy reality before choosing event rules.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


AISSTREAM_URL = "wss://stream.aisstream.io/v0/stream"

# This is the original two-box subscription shape that produced the first
# successful JSONL captures. The boxes cover the lower Elbe approach and the
# Hamburg port basin without one large rectangle over unrelated land/traffic.
HAMBURG_ELBE_BOUNDING_BOXES = [
    [[53.45, 8.55], [53.95, 9.75]],   # Lower Elbe approach toward Hamburg.
    [[53.42, 9.70], [53.65, 10.25]],  # Hamburg port basin and nearby Elbe.
]
HAMBURG_ELBE_UNION_BOUNDING_BOXES = [
    [[53.42, 8.55], [53.95, 10.25]],
]

# Position reports carry movement behavior. ShipStaticData carries vessel type,
# dimensions, destination, and ETA, which are self-reported but needed later as
# labels and weak reference fields. Class B reports matter because smaller craft
# often do not appear as classic PositionReport messages.
DEFAULT_MESSAGE_TYPES = [
    "PositionReport",
    "StandardClassBPositionReport",
    "ExtendedClassBPositionReport",
    "ShipStaticData",
]

POSITION_LIKE_TYPES = {
    "PositionReport",
    "StandardClassBPositionReport",
    "ExtendedClassBPositionReport",
}


class NoInitialMessagesError(Exception):
    """Raised when AISstream accepts a socket but sends no first payload."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def default_output_path() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%SZ")
    return Path("data") / "raw" / f"aisstream_hamburg_{stamp}.jsonl"


def load_api_key(cli_value: str | None) -> str:
    if cli_value:
        return cli_value.strip()

    env_value = os.getenv("AISSTREAM_API_KEY")
    if env_value:
        return env_value.strip()

    env_path = Path(".env")
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() == "AISSTREAM_API_KEY":
                value = value.strip()
                if value:
                    return value

    raise SystemExit(
        "Missing AISstream API key. Set AISSTREAM_API_KEY or pass --api-key. "
        "Keep real keys out of git."
    )


def get_metadata(payload: dict[str, Any]) -> dict[str, Any]:
    # AISstream examples have used both MetaData and Metadata. Supporting both
    # makes the collector resilient to that envelope spelling difference.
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


def build_subscription(
    *,
    api_key: str,
    api_key_field: str,
    bounding_boxes: list[list[list[float]]],
    message_types: list[str],
) -> dict[str, Any]:
    subscription: dict[str, Any] = {
        api_key_field: api_key,
        "BoundingBoxes": bounding_boxes,
    }
    if message_types:
        subscription["FilterMessageTypes"] = message_types
    return subscription


def subscription_variants(
    *,
    api_key: str,
    message_types: list[str],
    mode: str,
) -> list[tuple[str, dict[str, Any]]]:
    original = (
        "original-split-filtered",
        build_subscription(
            api_key=api_key,
            api_key_field="APIKey",
            bounding_boxes=HAMBURG_ELBE_BOUNDING_BOXES,
            message_types=message_types,
        ),
    )
    variants = {
        original[0]: original,
        "split-apikey-case-filtered": (
            "split-apikey-case-filtered",
            build_subscription(
                api_key=api_key,
                api_key_field="Apikey",
                bounding_boxes=HAMBURG_ELBE_BOUNDING_BOXES,
                message_types=message_types,
            ),
        ),
        "split-unfiltered": (
            "split-unfiltered",
            build_subscription(
                api_key=api_key,
                api_key_field="APIKey",
                bounding_boxes=HAMBURG_ELBE_BOUNDING_BOXES,
                message_types=[],
            ),
        ),
        "union-filtered": (
            "union-filtered",
            build_subscription(
                api_key=api_key,
                api_key_field="APIKey",
                bounding_boxes=HAMBURG_ELBE_UNION_BOUNDING_BOXES,
                message_types=message_types,
            ),
        ),
    }

    if mode == "auto":
        # Try the subscription that produced the first successful captures first.
        return [
            variants["original-split-filtered"],
            variants["split-apikey-case-filtered"],
            variants["split-unfiltered"],
            variants["union-filtered"],
        ]
    if mode not in variants:
        raise ValueError(f"Unsupported subscription mode: {mode}")
    return [variants[mode]]


class CollectionStats:
    def __init__(self) -> None:
        self.messages = 0
        self.message_types: Counter[str] = Counter()
        self.unique_mmsi: set[str] = set()
        self.missing_mmsi = 0
        self.position_messages_missing_position = 0
        self.names_by_mmsi: dict[str, set[str]] = defaultdict(set)

    def observe(self, payload: dict[str, Any]) -> None:
        self.messages += 1
        message_type = str(payload.get("MessageType", "Unknown"))
        self.message_types[message_type] += 1

        mmsi = extract_mmsi(payload)
        if mmsi:
            self.unique_mmsi.add(mmsi)
            name = extract_ship_name(payload)
            if name:
                self.names_by_mmsi[mmsi].add(name)
        else:
            self.missing_mmsi += 1

        if message_type in POSITION_LIKE_TYPES and not has_position(payload):
            self.position_messages_missing_position += 1

    def print_summary(self, output_path: Path) -> None:
        suspicious_name_changes = {
            mmsi: sorted(names)
            for mmsi, names in self.names_by_mmsi.items()
            if len(names) > 1
        }

        print("\nCollection summary")
        print(f"  Output file: {output_path}")
        print(f"  Raw messages: {self.messages}")
        print(f"  Unique MMSI values: {len(self.unique_mmsi)}")
        print(f"  Messages missing MMSI/UserID: {self.missing_mmsi}")
        print(
            "  Position-like messages missing coordinates: "
            f"{self.position_messages_missing_position}"
        )
        print("  Message types:")
        for message_type, count in self.message_types.most_common():
            print(f"    {message_type}: {count}")
        print(f"  MMSIs with multiple observed names: {len(suspicious_name_changes)}")
        for mmsi, names in list(suspicious_name_changes.items())[:10]:
            print(f"    {mmsi}: {', '.join(names[:5])}")


async def collect_once(
    *,
    api_key: str,
    output_path: Path,
    duration_seconds: float,
    message_types: list[str],
    first_message_timeout_seconds: float,
    subscription_mode: str,
) -> CollectionStats:
    try:
        import websockets
        from websockets.exceptions import WebSocketException
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Missing dependency 'websockets'. Install it with: python -m pip install -r requirements.txt"
        ) from exc

    reconnectable_errors = (
        OSError,
        asyncio.TimeoutError,
        WebSocketException,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    stats = CollectionStats()
    deadline = time.monotonic() + duration_seconds
    reconnect_attempt = 0
    preferred_variant_name: str | None = None

    output_file = None
    try:
        while time.monotonic() < deadline:
            variants = subscription_variants(
                api_key=api_key,
                message_types=message_types,
                mode=subscription_mode,
            )
            if preferred_variant_name:
                variants.sort(key=lambda item: item[0] != preferred_variant_name)

            made_progress = False
            for variant_name, subscription in variants:
                if time.monotonic() >= deadline:
                    break

                remaining = max(0.0, deadline - time.monotonic())
                try:
                    printable_subscription = dict(subscription)
                    printable_subscription["APIKey"] = "<hidden>"
                    printable_subscription["Apikey"] = "<hidden>"
                    print(
                        f"Connecting to AISstream for about {remaining / 60:.1f} more minutes "
                        f"using subscription variant '{variant_name}'...",
                        flush=True,
                    )
                    print(
                        "Subscription shape: "
                        f"boxes={len(subscription['BoundingBoxes'])}, "
                        f"filtered={'FilterMessageTypes' in subscription}, "
                        f"api_key_field={'APIKey' if 'APIKey' in subscription else 'Apikey'}",
                        flush=True,
                    )
                    connection_started_at = time.monotonic()
                    messages_on_connection = 0

                    async with websockets.connect(
                        AISSTREAM_URL,
                        open_timeout=15,
                        ping_interval=20,
                        ping_timeout=20,
                    ) as websocket:
                        reconnect_attempt = 0
                        # The subscription is sent immediately because AISstream
                        # closes sockets that do not subscribe within a few seconds.
                        await websocket.send(json.dumps(subscription))
                        print("WebSocket opened and subscription sent.", flush=True)

                        while time.monotonic() < deadline:
                            timeout = min(30.0, max(0.1, deadline - time.monotonic()))
                            try:
                                raw_message = await asyncio.wait_for(websocket.recv(), timeout=timeout)
                            except TimeoutError:
                                idle_seconds = time.monotonic() - connection_started_at
                                if messages_on_connection == 0 and idle_seconds >= first_message_timeout_seconds:
                                    raise NoInitialMessagesError(
                                        f"No AIS messages received for {idle_seconds:.0f}s "
                                        f"with variant '{variant_name}'."
                                    )
                                continue

                            received_at = utc_now_iso()
                            try:
                                payload = json.loads(raw_message)
                            except json.JSONDecodeError:
                                payload = {"raw_unparsed_message": raw_message}

                            if output_file is None:
                                output_file = output_path.open("a", encoding="utf-8", buffering=1)
                                print(f"First AIS message received. Writing JSONL to {output_path}", flush=True)

                            envelope = {
                                "received_at_utc": received_at,
                                "source": "aisstream.io",
                                "payload": payload,
                            }
                            # Append-only JSONL avoids rewriting a database file for
                            # every ping and remains readable even after interruption.
                            output_file.write(json.dumps(envelope, ensure_ascii=False) + "\n")
                            messages_on_connection += 1
                            made_progress = True
                            preferred_variant_name = variant_name

                            if isinstance(payload, dict):
                                if "error" in payload:
                                    print(f"AISstream error: {payload['error']}", file=sys.stderr)
                                    if "api key" in str(payload["error"]).lower():
                                        return stats
                                else:
                                    stats.observe(payload)

                            if stats.messages and stats.messages % 500 == 0:
                                print(
                                    f"Captured {stats.messages} messages from "
                                    f"{len(stats.unique_mmsi)} unique MMSIs...",
                                    flush=True,
                                )

                except NoInitialMessagesError as exc:
                    print(f"{exc} Trying next subscription variant...", file=sys.stderr, flush=True)
                    continue
                except reconnectable_errors as exc:
                    reconnect_attempt += 1
                    backoff_seconds = min(60, 2**reconnect_attempt)
                    print(
                        f"Connection problem: {exc}. Reconnecting in {backoff_seconds}s...",
                        file=sys.stderr,
                        flush=True,
                    )
                    await asyncio.sleep(min(backoff_seconds, max(0.0, deadline - time.monotonic())))
                    break

            if not made_progress and time.monotonic() < deadline:
                reconnect_attempt += 1
                backoff_seconds = min(60, 2**reconnect_attempt)
                print(
                    "No subscription variant produced AIS messages. "
                    f"Retrying all variants in {backoff_seconds}s...",
                    file=sys.stderr,
                    flush=True,
                )
                await asyncio.sleep(min(backoff_seconds, max(0.0, deadline - time.monotonic())))
    finally:
        if output_file is not None:
            output_file.close()

    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect raw AISstream messages for Hamburg and the Elbe approach."
    )
    parser.add_argument(
        "--duration-min",
        type=float,
        default=60.0,
        help="Collection window in minutes. Use 30-60 for the first smoke test.",
    )
    parser.add_argument(
        "--continuous",
        action="store_true",
        help="Run forever, writing one rotated JSONL file per --rotate-hours window.",
    )
    parser.add_argument(
        "--rotate-hours",
        type=float,
        default=6.0,
        help="When --continuous is used, start a new raw JSONL file every N hours.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Append-only JSONL output path. For --continuous, prefer the default rotated filenames.",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="AISstream API key. Prefer AISSTREAM_API_KEY or .env for normal use.",
    )
    parser.add_argument(
        "--message-types",
        nargs="+",
        default=DEFAULT_MESSAGE_TYPES,
        help="AISstream message types to collect.",
    )
    parser.add_argument(
        "--subscription-mode",
        choices=[
            "auto",
            "original-split-filtered",
            "split-apikey-case-filtered",
            "split-unfiltered",
            "union-filtered",
        ],
        default="auto",
        help="AISstream subscription variant. Default auto tries compatible variants until data arrives.",
    )
    parser.add_argument(
        "--first-message-timeout-sec",
        type=float,
        default=90.0,
        help="Seconds to wait for the first AIS payload before trying the next subscription variant.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    api_key = load_api_key(args.api_key)

    if args.continuous:
        if args.output:
            print(
                "Ignoring --output in --continuous mode so each rotation gets a fresh timestamped file."
            )

        rotate_seconds = max(60.0, args.rotate_hours * 60 * 60)
        print(
            "Starting continuous AIS collection. Press Ctrl+C to stop after the current write. "
            f"Rotating files every {rotate_seconds / 3600:.2f} hours."
        )
        try:
            while True:
                output_path = default_output_path()
                stats = asyncio.run(
                    collect_once(
                        api_key=api_key,
                        output_path=output_path,
                        duration_seconds=rotate_seconds,
                        message_types=args.message_types,
                        first_message_timeout_seconds=args.first_message_timeout_sec,
                        subscription_mode=args.subscription_mode,
                    )
                )
                stats.print_summary(output_path)
        except KeyboardInterrupt:
            print("\nStopped continuous AIS collection.")
        return

    output_path = args.output or default_output_path()
    duration_seconds = max(1.0, args.duration_min * 60)
    stats = asyncio.run(
        collect_once(
            api_key=api_key,
            output_path=output_path,
            duration_seconds=duration_seconds,
            message_types=args.message_types,
            first_message_timeout_seconds=args.first_message_timeout_sec,
            subscription_mode=args.subscription_mode,
        )
    )
    stats.print_summary(output_path)


if __name__ == "__main__":
    main()
