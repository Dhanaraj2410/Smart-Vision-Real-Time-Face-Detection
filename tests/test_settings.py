import os
import subprocess
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class SettingsValidationTests(unittest.TestCase):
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
