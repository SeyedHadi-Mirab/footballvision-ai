import os
import select
import signal
import subprocess
import sys
from pathlib import Path

import pytest

WORKER_SRC = Path(__file__).resolve().parents[2] / "src"


def _worker_environment() -> dict[str, str]:
    env = os.environ.copy()
    existing_path = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        str(WORKER_SRC) if not existing_path else os.pathsep.join((str(WORKER_SRC), existing_path))
    )
    return env


def test_check_mode_runs_startup_check_and_exits_successfully() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "footballvision_worker", "--check"],
        capture_output=True,
        check=False,
        env=_worker_environment(),
        text=True,
        timeout=5,
    )

    assert result.returncode == 0
    assert result.stdout.strip() == "worker startup check passed"


@pytest.mark.parametrize("shutdown_signal", [signal.SIGINT, signal.SIGTERM])
def test_default_mode_stays_running_and_shuts_down_gracefully(
    shutdown_signal: signal.Signals,
) -> None:
    process = subprocess.Popen(
        [sys.executable, "-m", "footballvision_worker"],
        env=_worker_environment(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    try:
        assert process.stdout is not None
        readable, _, _ = select.select([process.stdout], [], [], 5)
        assert readable, "worker did not announce startup"
        assert "worker started" in process.stdout.readline()
        assert process.poll() is None

        process.send_signal(shutdown_signal)
        output, _ = process.communicate(timeout=5)

        assert process.returncode == 0
        assert "worker stopped gracefully" in output
    finally:
        if process.poll() is None:
            process.terminate()
            process.communicate(timeout=5)
