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

    def test_production_requires_secret_key_and_mysql_db_name(self):
        env_no_secret = os.environ.copy()
        env_no_secret["DEBUG"] = "False"
        env_no_secret["SECRET_KEY"] = ""
        env_no_secret["DB_NAME"] = "smart_vision_db"
        res1 = subprocess.run(
            [sys.executable, "-c", "import config.settings"],
            cwd=PROJECT_ROOT,
            env=env_no_secret,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(res1.returncode, 0)
        self.assertIn("SECRET_KEY must be configured", res1.stderr)

        env_no_db = os.environ.copy()
        env_no_db["DEBUG"] = "False"
        env_no_db["SECRET_KEY"] = "test-prod-secret-key-0123456789"
        env_no_db["DB_NAME"] = ""
        res2 = subprocess.run(
            [sys.executable, "-c", "import config.settings"],
            cwd=PROJECT_ROOT,
            env=env_no_db,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(res2.returncode, 0)
        self.assertIn("DB_NAME is required in production", res2.stderr)

    def test_mysql_engine_selected_when_db_name_configured(self):
        environment = os.environ.copy()
        environment["DEBUG"] = "False"
        environment["SECRET_KEY"] = "test-prod-secret-key-0123456789"
        environment["DB_NAME"] = "smart_vision_db"
        environment["DB_USER"] = "smart_vision_app"
        environment["DB_HOST"] = "db.internal"
        environment["VIDEO_TASK_BACKEND"] = "celery"
        environment["CELERY_BROKER_URL"] = "redis://redis:6379/0"
        res = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import config.settings as s; "
                    "print(s.DATABASES['default']['ENGINE'], "
                    "s.DATABASES['default']['NAME'], "
                    "s.VIDEO_TASK_BACKEND)"
                ),
            ],
            cwd=PROJECT_ROOT,
            env=environment,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("django.db.backends.mysql smart_vision_db celery", res.stdout)


if __name__ == "__main__":
    unittest.main()
