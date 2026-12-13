import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tutee import settings  # noqa: E402


class SettingsTests(unittest.TestCase):
    def test_roundtrip(self):
        import tempfile

        cfg = settings.Config.defaults()
        cfg.app.port = 8123
        cfg.model.key = "coder-1.5b"
        cfg.fit.min_examples = 55
        cfg.gate.min_match = 0.61
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "config.toml"
            settings.save(cfg, path)
            loaded = settings.load(path)
        self.assertEqual(loaded.app.port, 8123)
        self.assertEqual(loaded.model.key, "coder-1.5b")
        self.assertEqual(loaded.fit.min_examples, 55)
        self.assertAlmostEqual(loaded.gate.min_match, 0.61)

    def test_unknown_key_is_rejected(self):
        import tempfile

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "config.toml"
            path.write_text("[fit]\nmin_example = 5\n", encoding="utf-8")
            with self.assertRaises(settings.ConfigError):
                settings.load(path)

    def test_bad_values_are_rejected(self):
        cfg = settings.Config.defaults()
        cfg.app.port = 80
        with self.assertRaises(settings.ConfigError):
            settings.validate(cfg)
        cfg = settings.Config.defaults()
        cfg.fit.holdout = 0.9
        with self.assertRaises(settings.ConfigError):
            settings.validate(cfg)

    def test_dump_is_valid_toml(self):
        import tomllib

        body = settings.dumps(settings.Config.defaults())
        parsed = tomllib.loads(body)
        self.assertEqual(parsed["app"]["port"], 7788)
        self.assertEqual(parsed["model"]["key"], "auto")
        self.assertEqual(parsed["model"]["quant"], "nf4")
        self.assertIn("idle", parsed)
        self.assertIn("teacher", parsed)

    def test_auto_model_and_teacher_validation(self):
        cfg = settings.Config.defaults()
        settings.validate(cfg)
        cfg.teacher.enabled = True
        with self.assertRaises(settings.ConfigError):
            settings.validate(cfg)
        cfg.teacher.repo = "Qwen/Qwen2.5-Coder-7B-Instruct"
        settings.validate(cfg)


if __name__ == "__main__":
    unittest.main()
