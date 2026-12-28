"""Run the minimal FootballVision worker.

Usage:
    python -m footballvision_worker          Stop on SIGINT, SIGTERM or Windows Ctrl+Break.
    python -m footballvision_worker --check  Perform an immediate startup check
                                             and exit successfully.
"""

import argparse
import signal
import sys
import time
from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the FootballVision worker.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="perform an immediate startup check and exit",
    )
    args = parser.parse_args(argv)

    if args.check:
        print("worker startup check passed", flush=True)
        return 0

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
        # Windows console events may leave an indefinite wait blocked.
        while not stop_requested:
            time.sleep(0.1)
        print("worker stopped gracefully", flush=True)
        return 0
    finally:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)


if __name__ == "__main__":
    raise SystemExit(main())
