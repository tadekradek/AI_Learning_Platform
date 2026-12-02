import os
import signal
import subprocess
import unittest
from unittest.mock import patch

import run


class LauncherTests(unittest.TestCase):
    @patch("run.BrowserMonitor")
    @patch("run.subprocess.Popen")
    def test_ctrl_c_is_forwarded_to_streamlit(
        self, popen, monitor_class
    ) -> None:
        process = popen.return_value
        process.wait.side_effect = [KeyboardInterrupt, 0]
        process.poll.return_value = None

        self.assertEqual(run.main(), 0)
        process.send_signal.assert_called_once_with(
            signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT
        )
        self.assertEqual(process.wait.call_count, 2)

    @patch("run.BrowserMonitor")
    @patch("run.subprocess.Popen")
    def test_normal_exit_code_is_returned(self, popen, monitor_class) -> None:
        popen.return_value.wait.return_value = 7

        self.assertEqual(run.main(), 7)
        popen.return_value.send_signal.assert_not_called()

    @patch("run.BrowserMonitor")
    @patch("run.subprocess.Popen")
    def test_disconnect_stops_streamlit(self, popen, monitor_class) -> None:
        process = popen.return_value
        process.wait.side_effect = [
            subprocess.TimeoutExpired("streamlit", run.POLL_INTERVAL_SECONDS),
            0,
        ]
        process.poll.return_value = None
        monitor = monitor_class.return_value
        monitor.should_shutdown.return_value = True

        self.assertEqual(run.main(), 0)
        process.send_signal.assert_called_once()
        monitor.stop.assert_called_once()


if __name__ == "__main__":
    unittest.main()
