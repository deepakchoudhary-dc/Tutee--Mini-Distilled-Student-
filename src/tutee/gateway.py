"""Loopback capture gateway for Anthropic and OpenAI traffic."""

from __future__ import annotations

import gzip
import hmac
import io
import json
import logging
import threading
import time
import zlib
from dataclasses import dataclass
from http.client import HTTPConnection, HTTPSConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from . import __version__, intake, ledger, wire
from .settings import Config

log = logging.getLogger("tutee.gateway")

HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "content-length",
    "host",
}

CAPTURE_OPENAI = {"/v1/chat/completions", "/v1/responses"}
CAPTURE_ANTHROPIC = {"/v1/messages"}
MAX_REQUEST = 64 * 1024 * 1024
CHUNK = 16 * 1024


@dataclass
class Route:
    source: str
    upstream: str
    path: str
    capture: bool


def _local_host(host: str, port: int) -> bool:
    if not host:
        return True
    host = host.lower()
    if host.startswith("["):
        return host in {f"[::1]:{port}", "[::1]"}
    return host in {f"127.0.0.1:{port}", f"localhost:{port}", "127.0.0.1", "localhost"}


def _client_name(user_agent: str) -> str:
    return intake.client_name(user_agent)


def _join_url(base: str, path: str) -> str:
    """Allow an upstream base that already ends in /v1."""
    base = base.rstrip("/")
    if base.endswith("/v1") and path.startswith("/v1/"):
        path = path[3:]
    return base + path


def _decompress(data: bytes, encoding: str, limit: int) -> bytes:
    encoding = (encoding or "").lower()
    if "gzip" in encoding:
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
                return stream.read(limit + 1)
        except (OSError, EOFError):
            return data
    if "deflate" in encoding:
        try:
            return zlib.decompressobj().decompress(data, limit + 1)
        except zlib.error:
            return data
    return data


def _answer(source: str, body: bytes, content_type: str) -> wire.AnswerView:
    if "text/event-stream" in content_type.lower():
        return wire.answer_from_sse(source, body.decode("utf-8", "replace"))
    try:
        payload = json.loads(body.decode("utf-8", "replace"))
    except json.JSONDecodeError:
        return wire.AnswerView()
    if not isinstance(payload, dict):
        return wire.AnswerView()
    return wire.answer_from_json(source, payload)


class Gateway:
    def __init__(
        self,
        config: Config,
        *,
        db_path: Path | None = None,
        port: int | None = None,
        token: str = "",
    ) -> None:
        self.config = config
        self.db_path = db_path
        self.token = token
        self.started = time.time()
        self._server = ThreadingHTTPServer(
            (config.app.host, port if port is not None else config.app.port),
            self._handler(),
        )
        self._server.daemon_threads = True
        self._server.gateway = self  # type: ignore[attr-defined]
        self.port = int(self._server.server_address[1])

    @property
    def url(self) -> str:
        host = "127.0.0.1" if self.config.app.host in {"127.0.0.1", "localhost"} else "[::1]"
        return f"http://{host}:{self.port}"

    def route(self, path: str, headers: Any) -> Route | None:
        if path.startswith("/anthropic/"):
            path = "/" + path[len("/anthropic/") :]
            return self._route_anthropic(path)
        if path.startswith("/openai/"):
            path = "/" + path[len("/openai/") :]
            return self._route_openai(path)
        if path in CAPTURE_ANTHROPIC or path.startswith("/v1/messages"):
            return self._route_anthropic(path)
        if path in CAPTURE_OPENAI:
            return self._route_openai(path)
        if path.startswith("/v1/"):
            # Ambiguous metadata routes: use the auth header to pick a provider.
            if headers.get("x-api-key") or headers.get("anthropic-version"):
                return self._route_anthropic(path, capture=False)
            return self._route_openai(path, capture=False)
        return None

    def _route_anthropic(self, path: str, capture: bool | None = None) -> Route:
        if capture is None:
            capture = path.rstrip("/") in CAPTURE_ANTHROPIC
        return Route("anthropic", self.config.app.upstream_anthropic, path, capture)

    def _route_openai(self, path: str, capture: bool | None = None) -> Route:
        if capture is None:
            capture = path.rstrip("/") in CAPTURE_OPENAI
        return Route("openai", self.config.app.upstream_openai, path, capture)

    def health(self) -> dict[str, Any]:
        try:
            conn = ledger.connect(self.db_path)
            try:
                stats = ledger.stats(conn)
            finally:
                conn.close()
        except Exception:  # pragma: no cover - health must never raise
            stats = {}
        return {
            "status": "ok",
            "app": "tutee",
            "version": __version__,
            "pid": __import__("os").getpid(),
            "port": self.port,
            "uptime_s": int(time.time() - self.started),
            "stats": stats,
        }

    def serve(self) -> None:
        self._server.serve_forever(poll_interval=0.5)

    def shutdown(self) -> None:
        self._server.shutdown()

    def close(self) -> None:
        self._server.server_close()

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        gateway = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            server_version = "Tutee"
            sys_version = ""

            def log_message(self, fmt: str, *args: Any) -> None:
                log.debug("%s - %s", self.address_string(), fmt % args)

            def _json(self, status: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
                self.close_connection = True

            def _guard(self) -> bool:
                if not _local_host(self.headers.get("Host", ""), gateway.port):
                    self._json(403, {"error": {"type": "tutee_host", "message": "bad host"}})
                    return False
                return True

            def _control(self) -> bool:
                path = urlsplit(self.path).path
                if path in {"/health", "/__tutee/health"}:
                    self._json(200, gateway.health())
                    return True
                if path == "/__tutee/stop":
                    token = ""
                    if "?" in self.path:
                        token = parse_qs(urlsplit(self.path).query).get("token", [""])[0]
                    token = token or self.headers.get("X-Tutee-Token", "")
                    if not gateway.token or not hmac.compare_digest(token, gateway.token):
                        self._json(403, {"error": {"type": "tutee_token", "message": "no"}})
                        return True
                    self._json(200, {"status": "stopping"})
                    threading.Thread(target=gateway.shutdown, daemon=True).start()
                    return True
                return False

            def do_OPTIONS(self) -> None:  # noqa: N802
                if not self._guard():
                    return
                self.send_response(204)
                self.send_header("Allow", "GET, POST, OPTIONS")
                self.send_header("Content-Length", "0")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True

            def do_GET(self) -> None:  # noqa: N802
                if not self._guard() or self._control():
                    return
                self._forward(b"")

            def do_POST(self) -> None:  # noqa: N802
                if not self._guard() or self._control():
                    return
                length = int(self.headers.get("Content-Length") or 0)
                if length > MAX_REQUEST:
                    self._json(
                        413,
                        {"error": {"type": "tutee_request", "message": "request too large"}},
                    )
                    return
                body = self.rfile.read(length) if length else b""
                self._forward(body)

            def _forward(self, body: bytes) -> None:
                route = gateway.route(urlsplit(self.path).path, self.headers)
                if route is None:
                    self._json(404, {"error": {"type": "tutee_route", "message": "not found"}})
                    return
                endpoint = route.path
                query = urlsplit(self.path).query
                if query:
                    route.path += "?" + query
                request_view = wire.RequestView(instruction="")
                if route.capture and body:
                    try:
                        payload = json.loads(body.decode("utf-8", "replace"))
                        if isinstance(payload, dict):
                            request_view = wire.extract_request(route.source, payload)
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        pass
                captured = bytearray()
                capture_limit = gateway.config.app.capture_limit_kb * 1024
                truncated = False
                started = False
                broken = False
                try:
                    conn = self._upstream(route)
                    headers = {
                        key: value
                        for key, value in self.headers.items()
                        if key.lower() not in HOP
                    }
                    upstream = urlsplit(route.upstream)
                    headers["Host"] = upstream.netloc
                    if body:
                        headers["Content-Length"] = str(len(body))
                    conn.request(
                        self.command,
                        _join_url(route.upstream, route.path),
                        body=body or None,
                        headers=headers,
                    )
                    response = conn.getresponse()
                    content_type = response.getheader("Content-Type", "")
                    self.send_response(response.status, response.reason)
                    started = True
                    for key, value in response.getheaders():
                        if key.lower() in HOP or key.lower() in {"content-length", "set-cookie"}:
                            continue
                        self.send_header(key, value)
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True
                    while True:
                        chunk = response.read(CHUNK)
                        if not chunk:
                            break
                        try:
                            self.wfile.write(chunk)
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError):
                            broken = True
                            break
                        if len(captured) < capture_limit:
                            room = capture_limit - len(captured)
                            captured.extend(chunk[:room])
                            if len(chunk) > room:
                                truncated = True
                        elif chunk:
                            truncated = True
                    conn.close()
                except (TimeoutError, OSError) as exc:
                    log.warning("upstream failed: %s", exc)
                    if not started and not self.wfile.closed:
                        self._json(
                            502,
                            {
                                "error": {
                                    "type": "tutee_upstream",
                                    "message": "the upstream API could not be reached",
                                }
                            },
                        )
                    return

                if broken or not route.capture or not captured or truncated:
                    return
                if response.status < 200 or response.status >= 300:
                    return
                encoding = response.getheader("Content-Encoding", "")
                decoded = _decompress(bytes(captured), encoding, capture_limit)
                if len(decoded) > capture_limit:
                    return
                answer = _answer(route.source, decoded, content_type)
                if not answer.text.strip():
                    return
                try:
                    db = ledger.connect(gateway.db_path)
                    try:
                        intake.ingest(
                            db,
                            source=route.source,
                            request=request_view,
                            answer=answer,
                            client=_client_name(self.headers.get("User-Agent", "")),
                            endpoint=endpoint,
                        )
                    finally:
                        db.close()
                except Exception:
                    log.exception("capture failed")

            def _upstream(self, route: Route) -> HTTPConnection:
                target = urlsplit(route.upstream)
                timeout = 600
                if target.scheme == "https":
                    return HTTPSConnection(target.hostname, target.port, timeout=timeout)
                return HTTPConnection(target.hostname, target.port, timeout=timeout)

        return Handler


def start(config: Config, *, port: int | None = None, token: str = "") -> Gateway:
    return Gateway(config, port=port, token=token)
