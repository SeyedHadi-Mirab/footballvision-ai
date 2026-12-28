import os
import signal
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

WORKER_SRC = Path(__file__).resolve().parents[2] / "src"
BACKEND_SRC = Path(__file__).resolve().parents[3] / "backend" / "src"


def _worker_environment() -> dict[str, str]:
    env = os.environ.copy()
    existing_path = env.get("PYTHONPATH")
    paths = [str(BACKEND_SRC), str(WORKER_SRC)]
    if existing_path:
        paths.append(existing_path)
    env["PYTHONPATH"] = os.pathsep.join(paths)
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


# On Windows SIGTERM kills the process and Ctrl+C cannot target a process group.
PROCESS_SIGNALS = (
    [signal.CTRL_BREAK_EVENT] if sys.platform == "win32" else [signal.SIGINT, signal.SIGTERM]
)


@pytest.mark.parametrize("shutdown_signal", PROCESS_SIGNALS)
def test_default_mode_stays_running_and_shuts_down_gracefully(
    shutdown_signal: int,
) -> None:
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
    with (
        ThreadPoolExecutor(max_workers=1) as reader,
        subprocess.Popen(
            [sys.executable, "-m", "footballvision_worker"],
            creationflags=flags,
            env=_worker_environment(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        ) as process,
    ):
        try:
            assert process.stdout is not None
            startup = reader.submit(process.stdout.readline).result(timeout=5)
            assert "worker started" in startup
            assert process.poll() is None

            process.send_signal(shutdown_signal)
            output, _ = process.communicate(timeout=5)

            assert process.returncode == 0
            assert "worker stopped gracefully" in output
        finally:
            if process.poll() is None:
                process.kill()


@pytest.mark.parametrize("shutdown_signal", [signal.SIGINT, signal.SIGTERM])
def test_shutdown_restores_signal_handler(
    shutdown_signal: signal.Signals,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from footballvision_worker import __main__ as worker

    previous = signal.getsignal(shutdown_signal)

    sent = False

    def interrupt_wait(_seconds: float) -> None:
        nonlocal sent
        assert not sent, "worker continued waiting after shutdown signal"
        sent = True
        assert signal.getsignal(shutdown_signal) != previous
        signal.raise_signal(shutdown_signal)

    monkeypatch.setattr(worker.time, "sleep", interrupt_wait)
    assert worker.main([]) == 0
    assert sent
    assert "worker stopped gracefully" in capsys.readouterr().out
    assert signal.getsignal(shutdown_signal) == previous
