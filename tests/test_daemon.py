import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tutee import daemon  # noqa: E402
from tutee.util import write_json  # noqa: E402


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def read(self):
        return json.dumps(self.payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeOpener:
    def __init__(self, payload=None, error=None):
        self.payload = payload
        self.error = error

    def open(self, *args, **kwargs):
        if self.error:
            raise self.error
        return FakeResponse(self.payload)


class DaemonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.old_home = os.environ.get("TUTEE_HOME")
        os.environ["TUTEE_HOME"] = self.temp.name

    def tearDown(self):
        self.temp.cleanup()
        if self.old_home is None:
            os.environ.pop("TUTEE_HOME", None)
        else:
            os.environ["TUTEE_HOME"] = self.old_home

    def state(self, **values):
        write_json(daemon.state_file(), {"port": 7788, "token": "secret", **values})

    def test_read_state_ignores_missing_and_malformed_files(self):
        self.assertIsNone(daemon.read_state())
        write_json(daemon.state_file(), [])
        self.assertIsNone(daemon.read_state())

    def test_probe_accepts_only_a_healthy_answer(self):
        self.state()
        with patch.object(
            daemon, "_opener", return_value=FakeOpener({"status": "ok", "port": 7788})
        ):
            health = daemon.probe()
        self.assertEqual(health["port"], 7788)

        with patch.object(daemon, "_opener", return_value=FakeOpener({"status": "starting"})):
            self.assertIsNone(daemon.probe())

        with patch.object(daemon, "_opener", return_value=FakeOpener(error=OSError("refused"))):
            self.assertIsNone(daemon.probe())

    def test_probe_needs_a_port(self):
        with patch.object(daemon, "_opener") as opener:
            self.assertIsNone(daemon.probe({"token": "secret"}))
        opener.assert_not_called()

    def test_stop_without_state(self):
        ok, message = daemon.stop()
        self.assertFalse(ok)
        self.assertIn("no daemon state", message)

    def test_stop_removes_a_stale_state_file(self):
        self.state()
        with patch.object(daemon, "probe", return_value=None):
            ok, message = daemon.stop()
        self.assertFalse(ok)
        self.assertIn("stale", message)
        self.assertFalse(daemon.state_file().exists())

    def test_stop_reports_success_once_health_disappears(self):
        self.state()
        with (
            patch.object(daemon, "probe", side_effect=[{"port": 7788}, None]),
            patch.object(daemon, "_opener", return_value=FakeOpener({})),
        ):
            ok, message = daemon.stop(timeout=1)
        self.assertTrue(ok)
        self.assertEqual(message, "stopped")


if __name__ == "__main__":
    unittest.main()
