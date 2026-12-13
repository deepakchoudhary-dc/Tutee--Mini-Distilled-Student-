import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tutee import doctor, hardware, settings  # noqa: E402


class DoctorTests(unittest.TestCase):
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

    def profile(self):
        return hardware.Profile(
            os_name="nt",
            machine="AMD64",
            python="3.11",
            cpu_count=8,
            ram_gb=16.0,
            disk_free_gb=200.0,
            gpu=hardware.Gpu(name="RTX 3060", vram_gb=12.0, driver="555", backend="cuda"),
        )

    def test_run_reports_the_whole_environment(self):
        root = Path(self.temp.name)
        with (
            patch.object(doctor.hardware, "detect", return_value=self.profile()),
            patch.object(doctor, "_torch", return_value=("warn", "torch not installed")),
            patch.object(doctor, "_port_free", return_value=True),
            patch.object(doctor.daemon, "probe", return_value=None),
            patch.object(doctor.host, "claude_path", return_value=root / "claude.json"),
            patch.object(doctor.host, "codex_path", return_value=root / "codex.toml"),
            patch.object(doctor.host, "opencode_path", return_value=root / "opencode.json"),
            patch.object(doctor.host, "autostart_status", return_value=""),
            patch.object(doctor.shutil, "which", return_value="git"),
        ):
            checks = doctor.run(settings.Config.defaults())

        by_name = {check.name: check for check in checks}
        for name in (
            "Settings",
            "Model plan",
            "Ledger",
            "Gateway",
            "GPU",
            "Torch",
            "ML packages",
            "Git",
            "Disk",
            "Claude Code",
            "Codex",
            "OpenCode",
            "Autostart",
            "Idle training",
            "Local teacher",
        ):
            self.assertIn(name, by_name)
        self.assertEqual(by_name["Gateway"].status, "ok")
        self.assertEqual(by_name["GPU"].status, "ok")
        self.assertIn("RTX 3060", by_name["GPU"].detail)
        self.assertEqual(by_name["Local teacher"].status, "warn")

    def test_render_marks_each_status(self):
        text = doctor.render(
            [
                doctor.Check("Fine", "ok", "all good"),
                doctor.Check("Maybe", "warn", "look here"),
                doctor.Check("Broken", "fail", "fix this"),
            ]
        )
        self.assertIn("[ok]", text)
        self.assertIn("[warn]", text)
        self.assertIn("[fail]", text)

    def test_main_returns_nonzero_when_a_check_fails(self):
        out = io.StringIO()
        with (
            patch.object(
                doctor, "run", return_value=[doctor.Check("Broken", "fail", "fix this")]
            ),
            contextlib.redirect_stdout(out),
        ):
            self.assertEqual(doctor.main([]), 1)
        self.assertIn("[fail]", out.getvalue())


if __name__ == "__main__":
    unittest.main()
