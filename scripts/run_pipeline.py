"""Run the processed-data pipeline from raw AIS captures to portfolio outputs.

This script intentionally does not collect new AIS data. It starts from the
raw JSONL files already saved in `data/raw/` and regenerates Stage 2-5 outputs
in dependency order:

1. Stage 2 event reconstruction
2. Stage 3 exploratory charts/report
3. Stage 4 anomaly flags/report
4. Stage 5 supervised vessel-type ML/report
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_LOG_DIR = PROJECT_ROOT / "data" / "processed" / "pipeline_runs"


@dataclass(frozen=True)
class PipelineStep:
    name: str
    description: str
    command: list[str]


def timestamp_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_steps(args: argparse.Namespace) -> list[PipelineStep]:
    python = args.python_executable
    steps = [
        PipelineStep(
            name="stage2",
            description="Reconstruct port events from raw AIS pings",
            command=[
                python,
                "scripts/reconstruct_events.py",
                "--input",
                str(args.raw_dir),
                "--events-output",
                str(args.events_output),
                "--summary-output",
                str(args.vessel_summary_output),
                "--sample-count",
                str(args.stage2_sample_count),
            ],
        ),
        PipelineStep(
            name="stage3",
            description="Regenerate exploratory analysis charts and report",
            command=[
                python,
                "scripts/stage3_eda.py",
                "--events",
                str(args.events_output),
                "--raw-dir",
                str(args.raw_dir),
                "--output-dir",
                str(args.stage3_output_dir),
                "--report",
                str(args.stage3_report),
            ],
        ),
        PipelineStep(
            name="stage4",
            description="Regenerate explainable anomaly flags and report",
            command=[
                python,
                "scripts/stage4_anomaly_detection.py",
                "--events",
                str(args.events_output),
                "--raw-dir",
                str(args.raw_dir),
                "--output-dir",
                str(args.stage4_output_dir),
                "--report",
                str(args.stage4_report),
            ],
        ),
        PipelineStep(
            name="stage5",
            description="Regenerate supervised vessel-type ML outputs and report",
            command=[
                python,
                "scripts/stage5_vessel_type_ml.py",
                "--events",
                str(args.events_output),
                "--raw-dir",
                str(args.raw_dir),
                "--output-dir",
                str(args.stage5_output_dir),
                "--report",
                str(args.stage5_report),
            ],
        ),
    ]

    skip = set(args.skip)
    if args.only:
        only = set(args.only)
        return [step for step in steps if step.name in only and step.name not in skip]
    return [step for step in steps if step.name not in skip]


def check_raw_inputs(raw_dir: Path) -> None:
    resolved = (PROJECT_ROOT / raw_dir).resolve() if not raw_dir.is_absolute() else raw_dir.resolve()
    raw_files = sorted(resolved.glob("aisstream_hamburg_*.jsonl"))
    non_empty = [path for path in raw_files if path.stat().st_size > 0]
    if not non_empty:
        raise SystemExit(
            f"No non-empty AIS JSONL files found in {resolved}. Run Stage 1 collection first."
        )


def format_command(command: list[str]) -> str:
    return " ".join(f'"{part}"' if " " in part else part for part in command)


def write_log(log_path: Path, lines: list[str]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_step(step: PipelineStep, *, dry_run: bool) -> tuple[bool, float]:
    print(f"\n[{timestamp_utc()}] {step.name}: {step.description}", flush=True)
    print(f"Command: {format_command(step.command)}", flush=True)
    if dry_run:
        return True, 0.0

    started = time.perf_counter()
    result = subprocess.run(step.command, cwd=PROJECT_ROOT)
    elapsed = time.perf_counter() - started
    ok = result.returncode == 0
    status = "OK" if ok else f"FAILED exit_code={result.returncode}"
    print(f"[{timestamp_utc()}] {step.name}: {status} ({elapsed:.1f}s)", flush=True)
    return ok, elapsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Stage 2-5 processing for the Hamburg AIS portfolio project."
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--events-output", type=Path, default=Path("data/processed/stage2_events.csv"))
    parser.add_argument(
        "--vessel-summary-output",
        type=Path,
        default=Path("data/processed/stage2_vessel_summary.csv"),
    )
    parser.add_argument("--stage3-output-dir", type=Path, default=Path("data/processed/stage3"))
    parser.add_argument("--stage4-output-dir", type=Path, default=Path("data/processed/stage4"))
    parser.add_argument("--stage5-output-dir", type=Path, default=Path("data/processed/stage5"))
    parser.add_argument("--stage3-report", type=Path, default=Path("docs/stage3_eda.md"))
    parser.add_argument("--stage4-report", type=Path, default=Path("docs/stage4_anomaly_detection.md"))
    parser.add_argument("--stage5-report", type=Path, default=Path("docs/stage5_vessel_type_ml.md"))
    parser.add_argument("--stage2-sample-count", type=int, default=0)
    parser.add_argument("--python-executable", default=sys.executable)
    parser.add_argument(
        "--skip",
        choices=["stage2", "stage3", "stage4", "stage5"],
        nargs="*",
        default=[],
        help="Stages to skip. Example: --skip stage4 stage5",
    )
    parser.add_argument(
        "--only",
        choices=["stage2", "stage3", "stage4", "stage5"],
        nargs="*",
        default=[],
        help="Run only selected stages. Example: --only stage5",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue to later stages if a stage fails. Default is fail fast.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the commands without executing them.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    check_raw_inputs(args.raw_dir)
    steps = build_steps(args)
    if not steps:
        raise SystemExit("No pipeline steps selected.")

    started_at = timestamp_utc()
    log_lines = [
        f"pipeline_started_utc={started_at}",
        f"project_root={PROJECT_ROOT}",
        f"dry_run={args.dry_run}",
    ]

    print("Hamburg AIS processing pipeline", flush=True)
    print(f"Project root: {PROJECT_ROOT}", flush=True)
    print(f"Selected stages: {', '.join(step.name for step in steps)}", flush=True)

    overall_ok = True
    total_elapsed = 0.0
    for step in steps:
        ok, elapsed = run_step(step, dry_run=args.dry_run)
        total_elapsed += elapsed
        log_lines.append(
            f"{step.name}: ok={ok} elapsed_seconds={elapsed:.1f} command={format_command(step.command)}"
        )
        if not ok:
            overall_ok = False
            if not args.continue_on_error:
                break

    finished_at = timestamp_utc()
    log_lines.extend(
        [
            f"pipeline_finished_utc={finished_at}",
            f"overall_ok={overall_ok}",
            f"total_elapsed_seconds={total_elapsed:.1f}",
        ]
    )
    log_name = f"pipeline_run_{finished_at.replace(':', '').replace('-', '')}.log"
    log_path = RUN_LOG_DIR / log_name
    if not args.dry_run:
        write_log(log_path, log_lines)
        print(f"\nRun log: {log_path}", flush=True)

    if not overall_ok:
        raise SystemExit("Pipeline failed. Check the stage output above.")

    if args.dry_run:
        print("\nDry run complete. No files were regenerated.", flush=True)
    else:
        print(f"\nPipeline complete in {total_elapsed:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
