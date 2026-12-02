import json
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable


class BrowserMonitor:
    def __init__(
        self,
        grace_seconds: float = 15,
        heartbeat_timeout_seconds: float = 8,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._grace_seconds = grace_seconds
        self._heartbeat_timeout_seconds = heartbeat_timeout_seconds
        self._clock = clock
        self._token = secrets.token_urlsafe(32)
        self._clients: dict[str, float] = {}
        self._has_seen_client = False
        self._disconnected_at: float | None = None
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        monitor = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                monitor._handle_presence(self)

            def log_message(self, format: str, *args: object) -> None:
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="notebook-browser-monitor",
            daemon=True,
        )
        self._thread.start()

    def environment(self) -> dict[str, str]:
        if self._server is None:
            raise RuntimeError("Browser monitor has not been started.")
        address, port = self._server.server_address
        return {
            "FINANCE_NOTEBOOK_MONITOR_URL": f"http://{address}:{port}/presence",
            "FINANCE_NOTEBOOK_MONITOR_TOKEN": self._token,
        }

    def should_shutdown(self) -> bool:
        now = self._clock()
        with self._lock:
            self._clients = {
                client_id: last_seen
                for client_id, last_seen in self._clients.items()
                if now - last_seen <= self._heartbeat_timeout_seconds
            }
            if self._clients or not self._has_seen_client:
                self._disconnected_at = None
                return False
            if self._disconnected_at is None:
                self._disconnected_at = now
            return now - self._disconnected_at >= self._grace_seconds

    def stop(self) -> None:
        if self._server is None:
            return
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2)
        self._server = None
        self._thread = None

    def _handle_presence(self, handler: BaseHTTPRequestHandler) -> None:
        if handler.path != "/presence":
            self._respond(handler, 404)
            return
        try:
            content_length = int(handler.headers.get("Content-Length", "0"))
            if content_length <= 0 or content_length > 2048:
                raise ValueError("Invalid request size.")
            payload = json.loads(handler.rfile.read(content_length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
            self._respond(handler, 400)
            return
        if not isinstance(payload, dict):
            self._respond(handler, 400)
            return

        token = payload.get("token")
        client_id = payload.get("client_id")
        state = payload.get("state")
        if (
            not isinstance(token, str)
            or not secrets.compare_digest(token, self._token)
        ):
            self._respond(handler, 403)
            return
        if (
            not isinstance(client_id, str)
            or not client_id
            or len(client_id) > 128
            or not isinstance(state, str)
            or state not in {"connected", "disconnected"}
        ):
            self._respond(handler, 400)
            return

        self._record_presence(client_id, state == "connected")
        self._respond(handler, 204)

    def _record_presence(self, client_id: str, connected: bool) -> None:
        now = self._clock()
        with self._lock:
            if connected:
                self._has_seen_client = True
                self._clients[client_id] = now
                self._disconnected_at = None
                return

            self._clients.pop(client_id, None)
            if self._has_seen_client and not self._clients:
                self._disconnected_at = now

    @staticmethod
    def _respond(handler: BaseHTTPRequestHandler, status: int) -> None:
        handler.send_response(status)
        handler.send_header("Access-Control-Allow-Origin", "*")
        handler.send_header("Cache-Control", "no-store")
        handler.send_header("Content-Length", "0")
        handler.end_headers()
