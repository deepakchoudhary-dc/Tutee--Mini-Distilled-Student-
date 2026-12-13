import gzip
import http.client
import json
import os
import socket
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tutee import gateway, ledger, settings  # noqa: E402


class FakeUpstream(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            events = [
                {
                    "type": "message_start",
                    "message": {"model": "fake", "usage": {"input_tokens": 11}},
                },
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": "feat: "},
                },
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": "stream"},
                },
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn"},
                    "usage": {"output_tokens": 6},
                },
            ]
            for event in events:
                self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            self.close_connection = True
            return
        if self.path.endswith("/chat/completions"):
            payload = {
                "model": "fake-gpt",
                "choices": [
                    {"message": {"content": "docs: openai path"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 4},
            }
        else:
            payload = {
                "model": "fake",
                "content": [{"type": "text", "text": "fix: json path"}],
                "usage": {"input_tokens": 9, "output_tokens": 5},
                "stop_reason": "end_turn",
            }
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class GatewayTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.old_home = os.environ.get("TUTEE_HOME")
        os.environ["TUTEE_HOME"] = self.temp.name
        self.upstream = ThreadingHTTPServer(("127.0.0.1", 0), FakeUpstream)
        self.up_thread = threading.Thread(target=self.upstream.serve_forever, daemon=True)
        self.up_thread.start()
        cfg = settings.Config.defaults()
        cfg.app.upstream_anthropic = f"http://127.0.0.1:{self.upstream.server_address[1]}"
        cfg.app.upstream_openai = cfg.app.upstream_anthropic
        self.gateway = gateway.Gateway(cfg, port=0, token="token")
        self.gw_thread = threading.Thread(target=self.gateway.serve, daemon=True)
        self.gw_thread.start()

    def tearDown(self):
        self.gateway.shutdown()
        self.gateway.close()
        self.upstream.shutdown()
        self.upstream.server_close()
        if self.old_home is None:
            os.environ.pop("TUTEE_HOME", None)
        else:
            os.environ["TUTEE_HOME"] = self.old_home
        self.temp.cleanup()

    def post(self, path, body, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.gateway.port, timeout=5)
        payload = json.dumps(body).encode()
        base = {"Content-Type": "application/json", "Content-Length": str(len(payload))}
        base.update(headers or {})
        conn.request("POST", path, body=payload, headers=base)
        response = conn.getresponse()
        data = response.read()
        status = response.status
        conn.close()
        return status, data

    def test_anthropic_json_and_stream(self):
        body = {
            "model": "claude",
            "messages": [{"role": "user", "content": "Write a commit message for this diff"}],
        }
        status, data = self.post("/v1/messages", body, {"User-Agent": "claude-cli/1.0"})
        self.assertEqual(status, 200)
        self.assertIn(b"fix: json path", data)
        stream = {**body, "stream": True}
        status, data = self.post("/v1/messages", stream, {"User-Agent": "claude-cli/1.0"})
        self.assertEqual(status, 200)
        self.assertIn(b"feat: ", data)
        self.assertIn(b"stream", data)
        conn = ledger.connect()
        try:
            rows = ledger.captures(conn)
        finally:
            conn.close()
        answers = {row["answer"] for row in rows}
        self.assertIn("fix: json path", answers)
        self.assertIn("feat: stream", answers)
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row["client"] == "claude-code" for row in rows))

    def test_query_is_forwarded_but_not_persisted(self):
        body = {
            "model": "claude",
            "messages": [{"role": "user", "content": "Explain the parser"}],
        }
        status, _data = self.post("/v1/messages?api_key=secret-value", body)
        self.assertEqual(status, 200)
        conn = ledger.connect()
        try:
            rows = ledger.captures(conn)
        finally:
            conn.close()
        meta = json.loads(rows[0]["meta"])
        self.assertEqual(meta["endpoint"], "/v1/messages")
        self.assertNotIn("secret-value", rows[0]["meta"])

    def test_decompression_is_bounded(self):
        compressed = gzip.compress(b"x" * 1_000_000)
        decoded = gateway._decompress(compressed, "gzip", 1024)
        self.assertEqual(len(decoded), 1025)

    def test_openai_prefix(self):
        body = {
            "model": "gpt",
            "messages": [{"role": "user", "content": "Explain the parser"}],
        }
        status, data = self.post(
            "/openai/v1/chat/completions", body, {"User-Agent": "codex/1.0"}
        )
        self.assertEqual(status, 200)
        self.assertIn(b"docs: openai path", data)
        conn = ledger.connect()
        try:
            rows = ledger.captures(conn)
        finally:
            conn.close()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["client"], "codex")
        self.assertEqual(rows[0]["source"], "openai")

    def test_host_guard(self):
        sock = socket.create_connection(("127.0.0.1", self.gateway.port), timeout=5)
        sock.sendall(b"GET /health HTTP/1.1\r\nHost: evil.example\r\nConnection: close\r\n\r\n")
        data = b""
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            data += chunk
        sock.close()
        self.assertIn(b"403", data.split(b"\r\n", 1)[0])

    def test_health(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.gateway.port, timeout=5)
        conn.request("GET", "/health")
        response = conn.getresponse()
        payload = json.loads(response.read())
        conn.close()
        self.assertEqual(response.status, 200)
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["port"], self.gateway.port)

    def test_upstream_url_join(self):
        self.assertEqual(
            gateway._join_url("https://api.openai.com", "/v1/chat/completions"),
            "https://api.openai.com/v1/chat/completions",
        )
        self.assertEqual(
            gateway._join_url("https://openrouter.ai/api/v1", "/v1/chat/completions"),
            "https://openrouter.ai/api/v1/chat/completions",
        )
        self.assertEqual(
            gateway._join_url("http://127.0.0.1:11434", "/v1/chat/completions?x=1"),
            "http://127.0.0.1:11434/v1/chat/completions?x=1",
        )


if __name__ == "__main__":
    unittest.main()
