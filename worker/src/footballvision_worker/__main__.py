"""Run the minimal FootballVision worker.

Usage:
    python -m footballvision_worker          Run until SIGINT or SIGTERM, then
                                             shut down cleanly.
    python -m footballvision_worker --check  Perform an immediate startup check
                                             and exit successfully.
"""

import argparse
import signal
import threading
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

    stop_requested = threading.Event()
    previous_handlers = {
        signum: signal.getsignal(signum) for signum in (signal.SIGINT, signal.SIGTERM)
    }

    def request_shutdown(_signum: int, _frame: object) -> None:
        stop_requested.set()

    try:
        for signum in previous_handlers:
            signal.signal(signum, request_shutdown)

        print("worker started; waiting for SIGINT or SIGTERM", flush=True)
        stop_requested.wait()
        print("worker stopped gracefully", flush=True)
        return 0
    finally:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)


if __name__ == "__main__":
    raise SystemExit(main())
