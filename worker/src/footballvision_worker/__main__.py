"""Run the minimal FootballVision worker.

Usage:
    python -m footballvision_worker          Stop on SIGINT, SIGTERM or Windows Ctrl+Break.
    python -m footballvision_worker --check  Perform an immediate startup check
                                             and exit successfully.
"""

import argparse
import os
import signal
import sys
import time
from collections.abc import Sequence
from pathlib import Path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the FootballVision worker.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="perform an immediate startup check and exit",
    )
    parser.add_argument(
        "--database-path",
        type=Path,
        default=Path(os.getenv("FOOTBALLVISION_DATABASE_PATH", ".data/footballvision.sqlite3")),
    )
    parser.add_argument(
        "--analysis-root",
        type=Path,
        default=Path(os.getenv("FOOTBALLVISION_ANALYSIS_ROOT", ".data/analysis")),
    )
    parser.add_argument("--poll-seconds", type=float, default=1.0)
    parser.add_argument("--once", action="store_true", help="process at most one queued job")
    args = parser.parse_args(argv)

    if args.check:
        print("worker startup check passed", flush=True)
        return 0
    if args.poll_seconds <= 0:
        parser.error("--poll-seconds must be positive")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(args.analysis_root / ".ultralytics"))

    from footballvision.infrastructure.job_queue import SqliteJobQueue
    from footballvision.jobs.service import SqliteJobRepository

    from footballvision_worker.runtime import run_one_job

    SqliteJobRepository(args.database_path).recover_stale_running()
    SqliteJobQueue(args.database_path).reconcile()

    shutdown_signals = [signal.SIGINT, signal.SIGTERM]
    if sys.platform == "win32":
        shutdown_signals.append(signal.SIGBREAK)
    previous_handlers = {sig: signal.getsignal(sig) for sig in shutdown_signals}
    stop_requested = False

    def request_shutdown(_signum: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True

    try:
        for signum in previous_handlers:
            signal.signal(signum, request_shutdown)

        names = " or ".join(sig.name for sig in shutdown_signals)
        print(f"worker started; waiting for {names}", flush=True)
        while not stop_requested:
            processed = run_one_job(args.database_path, args.analysis_root)
            if args.once or (stop_requested and not processed):
                break
            if not processed:
                time.sleep(
                    min(args.poll_seconds, 0.1 if sys.platform == "win32" else args.poll_seconds)
                )
        print("worker stopped gracefully", flush=True)
        return 0
    finally:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)


if __name__ == "__main__":
    raise SystemExit(main())
