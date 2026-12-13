import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tutee import vault  # noqa: E402


class VaultTests(unittest.TestCase):
    def test_redacts_common_credentials(self):
        aws = "AKIA" + "Z7XQ2PLM4NBV8KWD"
        github = "ghp" + "_aB3dEfGh1jKlMn0pQrStUvWxYz0123456789"
        anthropic = "sk-ant-" + "api03-" + "aB3_x-9" * 8
        password = "DB_PASSWORD=" + "hunter2!x"
        text = f"{aws}\n{github}\n{anthropic}\n{password}\n"
        cleaned = vault.scrub(text)
        self.assertNotIn(aws, cleaned)
        self.assertNotIn(github, cleaned)
        self.assertNotIn(anthropic, cleaned)
        self.assertNotIn("hunter2!x", cleaned)
        self.assertIn("[redacted:aws-key]", cleaned)
        self.assertIn("[redacted:assignment]", cleaned)

    def test_private_key_block(self):
        key = "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END RSA PRIVATE KEY-----"
        cleaned = vault.scrub(f"key:\n{key}\n")
        self.assertNotIn("MIIEowIBAAKCAQEA", cleaned)
        self.assertIn("[redacted:private-key]", cleaned)

    def test_url_password(self):
        cleaned = vault.scrub("postgres://admin:s3cretpass@db.local/app")
        self.assertNotIn("s3cretpass", cleaned)
        self.assertIn("postgres://admin:", cleaned)

    def test_idempotent(self):
        once = vault.scrub("OPENAI_API_KEY=" + "sk-" + "a" * 30)
        twice = vault.scrub(once)
        self.assertEqual(once, twice)

    def test_normal_code_survives(self):
        text = 'token = get_token()\nmax_tokens = 4096\nprint("hello")'
        self.assertEqual(vault.scrub(text), text)


if __name__ == "__main__":
    unittest.main()
