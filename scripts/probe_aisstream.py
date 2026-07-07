"""Probe AISstream directly and print the first raw WebSocket response.

Use this when the collector connects poorly or receives no messages. It avoids
file writing so we can separate AISstream/API/subscription issues from storage.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path


AISSTREAM_URL = "wss://stream.aisstream.io/v0/stream"

HAMBURG_ELBE_BOUNDING_BOX = [[53.42, 8.55], [53.95, 10.25]]
LEGACY_SPLIT_HAMBURG_ELBE_BOUNDING_BOXES = [
    [[53.45, 8.55], [53.95, 9.75]],
    [[53.42, 9.70], [53.65, 10.25]],
]

GLOBAL_BOUNDING_BOX = [[-90, -180], [90, 180]]


def load_api_key(cli_value: str | None) -> str:
    if cli_value:
        return cli_value.strip()
    if os.getenv("AISSTREAM_API_KEY"):
        return os.environ["AISSTREAM_API_KEY"].strip()

    env_path = Path(".env")
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() == "AISSTREAM_API_KEY" and value.strip():
                return value.strip()

    raise SystemExit("Missing AISSTREAM_API_KEY or --api-key.")


def bounding_boxes_for_mode(mode: str) -> list[list[list[float]]]:
    if mode == "hamburg-union":
        return [HAMBURG_ELBE_BOUNDING_BOX]
    if mode == "hamburg-split":
        return LEGACY_SPLIT_HAMBURG_ELBE_BOUNDING_BOXES
    if mode == "global":
        return [GLOBAL_BOUNDING_BOX]
    raise ValueError(f"Unsupported bounding box mode: {mode}")


async def probe(
    api_key: str,
    timeout_seconds: float,
    all_message_types: bool,
    bbox_mode: str,
) -> None:
    import websockets

    subscription = {
        "APIKey": api_key,
        "BoundingBoxes": bounding_boxes_for_mode(bbox_mode),
    }
    if not all_message_types:
        subscription["FilterMessageTypes"] = [
            "PositionReport",
            "StandardClassBPositionReport",
            "ExtendedClassBPositionReport",
            "ShipStaticData",
        ]

    print(f"Opening WebSocket: {AISSTREAM_URL}", flush=True)
    async with websockets.connect(AISSTREAM_URL, open_timeout=20) as websocket:
        print("WebSocket opened. Sending subscription:", flush=True)
        printable_subscription = dict(subscription)
        printable_subscription["APIKey"] = "<hidden>"
        print(json.dumps(printable_subscription, indent=2), flush=True)

        await websocket.send(json.dumps(subscription))
        print(f"Waiting up to {timeout_seconds:.0f}s for first response...", flush=True)
        try:
            raw_message = await asyncio.wait_for(websocket.recv(), timeout=timeout_seconds)
        except TimeoutError:
            print(
                "No AISstream response arrived before timeout. The WebSocket opened and "
                "the subscription was sent, so this is not a local file-writing issue.",
                file=sys.stderr,
            )
            raise SystemExit(2) from None

    print("First raw AISstream response:")
    print(raw_message)


async def run_diagnostics(api_key: str, timeout_seconds: float) -> int:
    checks = [
        ("global", True),
        ("hamburg-union", True),
        ("hamburg-split", True),
        ("hamburg-union", False),
    ]

    for bbox_mode, all_message_types in checks:
        print("\n" + "=" * 72)
        print(
            f"Diagnostic check: bbox_mode={bbox_mode}, "
            f"all_message_types={all_message_types}"
        )
        try:
            await probe(
                api_key=api_key,
                timeout_seconds=timeout_seconds,
                all_message_types=all_message_types,
                bbox_mode=bbox_mode,
            )
            print(f"PASS: received data for bbox_mode={bbox_mode}")
            return 0
        except SystemExit as exc:
            if exc.code != 2:
                raise
            print(f"TIMEOUT: no data for bbox_mode={bbox_mode}")
        except Exception as exc:
            print(f"ERROR: {type(exc).__name__}: {exc}")

    print("\nAll diagnostic subscriptions timed out or errored.")
    return 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Print the first raw AISstream WebSocket response.")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--timeout-sec", type=float, default=60.0)
    parser.add_argument(
        "--all-message-types",
        action="store_true",
        help="Do not send FilterMessageTypes.",
    )
    parser.add_argument(
        "--bbox-mode",
        choices=["hamburg-union", "hamburg-split", "global"],
        default="hamburg-union",
        help="Bounding box subscription mode. Use global only for a short connectivity/account probe.",
    )
    parser.add_argument(
        "--diagnose",
        action="store_true",
        help="Run a short sequence of global and Hamburg subscription checks.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    api_key = load_api_key(args.api_key)
    if args.diagnose:
        raise SystemExit(asyncio.run(run_diagnostics(api_key, args.timeout_sec)))

    asyncio.run(
        probe(
            api_key=api_key,
            timeout_seconds=args.timeout_sec,
            all_message_types=args.all_message_types,
            bbox_mode=args.bbox_mode,
        )
    )


if __name__ == "__main__":
    main()
