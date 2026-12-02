import json
import unittest
from urllib.request import Request, urlopen

from finance_notebook.browser_monitor import BrowserMonitor


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class BrowserMonitorTests(unittest.TestCase):
    def test_disconnect_grace_allows_reconnection(self) -> None:
        clock = FakeClock()
        monitor = BrowserMonitor(
            grace_seconds=5,
            heartbeat_timeout_seconds=3,
            clock=clock,
        )
        monitor.start()
        try:
            environment = monitor.environment()
            endpoint = environment["FINANCE_NOTEBOOK_MONITOR_URL"]
            payload = {
                "token": environment["FINANCE_NOTEBOOK_MONITOR_TOKEN"],
                "client_id": "test-tab",
                "state": "connected",
            }
            self._send(endpoint, payload)
            self.assertFalse(monitor.should_shutdown())

            payload["state"] = "disconnected"
            self._send(endpoint, payload)
            clock.now = 4
            self.assertFalse(monitor.should_shutdown())

            payload["state"] = "connected"
            self._send(endpoint, payload)
            clock.now = 20
            self.assertFalse(monitor.should_shutdown())

            payload["state"] = "disconnected"
            self._send(endpoint, payload)
            clock.now = 25
            self.assertTrue(monitor.should_shutdown())
        finally:
            monitor.stop()

    @staticmethod
    def _send(url: str, payload: dict[str, str]) -> None:
        request = Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "text/plain"},
            method="POST",
        )
        with urlopen(request, timeout=2) as response:
            if response.status != 204:
                raise AssertionError(f"Unexpected response: {response.status}")


if __name__ == "__main__":
    unittest.main()
