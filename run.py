import os
import signal
import subprocess
import sys
from pathlib import Path

from finance_notebook.browser_monitor import BrowserMonitor


PROJECT_DIR = Path(__file__).resolve().parent
APP_PATH = PROJECT_DIR / "app.py"
POLL_INTERVAL_SECONDS = 1


def _stop_process(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return

    interrupt_signal = (
        signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT
    )
    try:
        process.send_signal(interrupt_signal)
    except ProcessLookupError:
        return

    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    except KeyboardInterrupt:
        process.terminate()
        process.wait()


def main() -> int:
    process_group_options = (
        {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        if os.name == "nt"
        else {"start_new_session": True}
    )
    monitor = BrowserMonitor()
    try:
        monitor.start()
        environment = os.environ.copy()
        environment.update(monitor.environment())
        process = subprocess.Popen(
            [sys.executable, "-m", "streamlit", "run", str(APP_PATH)],
            cwd=PROJECT_DIR,
            env=environment,
            **process_group_options,
        )
        while True:
            try:
                return process.wait(timeout=POLL_INTERVAL_SECONDS)
            except subprocess.TimeoutExpired:
                if monitor.should_shutdown():
                    _stop_process(process)
                    return 0
    except KeyboardInterrupt:
        if "process" in locals():
            _stop_process(process)
        return 0
    finally:
        monitor.stop()


if __name__ == "__main__":
    raise SystemExit(main())
