import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tutee import host, settings  # noqa: E402


class HostConfigTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.home = Path(self.temp.name)
        self.cfg = settings.Config.defaults()

    def tearDown(self):
        self.temp.cleanup()

    def test_claude_link_refuses_foreign_value(self):
        path = self.home / ".claude" / "settings.json"
        path.parent.mkdir(parents=True)
        path.write_text(
            json.dumps({"env": {"ANTHROPIC_BASE_URL": "http://other:1234"}}),
            encoding="utf-8",
        )
        with self.assertRaises(host.HostError):
            host.link_claude(self.cfg, home=self.home)
        self.assertEqual(
            json.loads(path.read_text())["env"]["ANTHROPIC_BASE_URL"],
            "http://other:1234",
        )
        target = host.link_claude(self.cfg, force=True, home=self.home)
        self.assertEqual(str(target), str(path))
        self.assertEqual(
            json.loads(path.read_text())["env"]["ANTHROPIC_BASE_URL"],
            "http://127.0.0.1:7788",
        )
        self.assertTrue(path.with_name("settings.json.tutee.bak").exists())
        self.assertTrue(host.unlink_claude(self.cfg, home=self.home))
        self.assertNotIn("ANTHROPIC_BASE_URL", path.read_text())

    def test_claude_preserves_other_settings(self):
        path = self.home / ".claude" / "settings.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"theme": "dark", "env": {"FOO": "bar"}}), encoding="utf-8")
        host.link_claude(self.cfg, home=self.home)
        data = json.loads(path.read_text())
        self.assertEqual(data["theme"], "dark")
        self.assertEqual(data["env"]["FOO"], "bar")

    def test_codex_root_key_and_tables(self):
        path = self.home / ".codex" / "config.toml"
        path.parent.mkdir(parents=True)
        path.write_text('model = "gpt-5"\n\n[profile.work]\nmodel = "o3"\n', encoding="utf-8")
        host.link_codex(self.cfg, home=self.home)
        text = path.read_text()
        self.assertTrue(text.startswith('openai_base_url = "http://127.0.0.1:7788/openai/v1"'))
        self.assertIn('[profile.work]', text)
        self.assertTrue(host.unlink_codex(self.cfg, home=self.home))
        self.assertNotIn("openai_base_url", path.read_text())

    def test_codex_refuses_foreign_value(self):
        path = self.home / ".codex" / "config.toml"
        path.parent.mkdir(parents=True)
        path.write_text('openai_base_url = "http://elsewhere/v1"\n', encoding="utf-8")
        with self.assertRaises(host.HostError):
            host.link_codex(self.cfg, home=self.home)
        self.assertIn("elsewhere", path.read_text())

    def test_opencode_preserves_other_providers(self):
        path = self.home / ".config" / "opencode" / "opencode.json"
        path.parent.mkdir(parents=True)
        path.write_text(
            json.dumps(
                {
                    "$schema": "https://opencode.ai/config.json",
                    "providers": {"openai": {"models": {"gpt-5": {}}}},
                }
            ),
            encoding="utf-8",
        )
        host.link_opencode(self.cfg, home=self.home)
        data = json.loads(path.read_text())
        self.assertEqual(
            data["providers"]["openai"]["settings"]["baseURL"],
            "http://127.0.0.1:7788/openai/v1",
        )
        self.assertIn("gpt-5", data["providers"]["openai"]["models"])
        self.assertTrue(host.unlink_opencode(self.cfg, home=self.home))
        data = json.loads(path.read_text())
        self.assertNotIn("settings", data["providers"]["openai"])

    def test_opencode_refuses_foreign_value(self):
        path = self.home / ".config" / "opencode" / "opencode.json"
        path.parent.mkdir(parents=True)
        path.write_text(
            json.dumps({"providers": {"anthropic": {"settings": {"baseURL": "http://other"}}}}),
            encoding="utf-8",
        )
        with self.assertRaises(host.HostError):
            host.link_opencode(self.cfg, provider="anthropic", home=self.home)
        self.assertIn("other", path.read_text())

    def test_empty_message(self):
        self.assertTrue(host.is_empty_message(""))
        self.assertTrue(host.is_empty_message("\n# Please enter a message\n"))
        self.assertFalse(host.is_empty_message("fix: x\n"))


@unittest.skipUnless(shutil.which("git"), "git is required")
class HookTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.repo = Path(self.temp.name)
        subprocess.run(["git", "init", "-q", str(self.repo)], check=True)

    def tearDown(self):
        self.temp.cleanup()

    def test_install_and_refuse_foreign(self):
        path = Path(host.install_hook(self.repo)["hook"])
        self.assertTrue(path.exists())
        self.assertIn(host.MARKER, path.read_text(encoding="utf-8"))
        self.assertTrue(host.hook_installed(self.repo))
        host.install_hook(self.repo)
        path.write_text("#!/bin/sh\necho foreign\n", encoding="utf-8")
        with self.assertRaises(host.HostError):
            host.install_hook(self.repo)
        self.assertFalse(host.uninstall_hook(self.repo))

    def test_uninstall_own_hook(self):
        host.install_hook(self.repo)
        self.assertTrue(host.uninstall_hook(self.repo))
        self.assertFalse(host.hook_installed(self.repo))


if __name__ == "__main__":
    unittest.main()
