import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from config.settings import env_bool

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class SettingsValidationTests(unittest.TestCase):
    def test_environment_boolean_accepts_documented_values(self):
        for value in ("1", "true", "yes", "on"):
            with self.subTest(value=value), patch.dict(
                os.environ,
                {"TEST_SETTING": value},
            ):
                self.assertTrue(env_bool("TEST_SETTING"))
        for value in ("0", "false", "no", "off"):
            with self.subTest(value=value), patch.dict(
                os.environ,
                {"TEST_SETTING": value},
            ):
                self.assertFalse(env_bool("TEST_SETTING", default=True))

    def test_environment_boolean_rejects_misspelled_values(self):
        with patch.dict(os.environ, {"TEST_SETTING": "tru"}):
            with self.assertRaisesRegex(RuntimeError, "TEST_SETTING"):
                env_bool("TEST_SETTING")

    def test_max_upload_size_must_be_positive(self):
        for value in ("0", "-1"):
            with self.subTest(value=value):
                environment = os.environ.copy()
                environment["MAX_UPLOAD_SIZE"] = value
                result = subprocess.run(
                    [sys.executable, "-c", "import config.settings"],
                    cwd=PROJECT_ROOT,
                    env=environment,
                    capture_output=True,
                    text=True,
                    check=False,
                )

                self.assertNotEqual(result.returncode, 0)
                self.assertIn(
                    "MAX_UPLOAD_SIZE must be a positive",
                    result.stderr,
                )


if __name__ == "__main__":
    unittest.main()
