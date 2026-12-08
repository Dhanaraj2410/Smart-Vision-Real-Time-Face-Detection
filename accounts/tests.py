from io import BytesIO
import tempfile
from unittest.mock import MagicMock, patch

from django.contrib.auth import get_user_model
from django.core.exceptions import ValidationError
from django.core.files.uploadedfile import SimpleUploadedFile
from django.db import OperationalError
from django.test import TestCase, override_settings
from PIL import Image

from .validators import validate_profile_image

User = get_user_model()


class PublicAccountRouteTests(TestCase):
    def test_health_checks_only_accept_get_requests(self):
        self.assertEqual(self.client.post("/healthz/").status_code, 405)
        self.assertEqual(self.client.post("/readyz/").status_code, 405)

    def test_readiness_check_reports_database_availability(self):
        connection = MagicMock()
        with patch("config.urls.connections", {"default": connection}):
            response = self.client.get("/readyz/")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})
        connection.cursor.assert_called_once()

    def test_readiness_check_returns_service_unavailable_on_database_error(self):
        connection = MagicMock()
        connection.cursor.side_effect = OperationalError("database unavailable")
        with patch("config.urls.connections", {"default": connection}):
            response = self.client.get("/readyz/")

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json(), {"status": "unavailable"})

    def test_readiness_check_returns_service_unavailable_when_media_unwritable(self):
        with patch("config.urls.tempfile.NamedTemporaryFile", side_effect=OSError("read-only")):
            response = self.client.get("/readyz/")

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json(), {"status": "unavailable"})

    def test_public_detection_and_information_pages_load_without_an_account(self):
        for path in (
            "/",
            "/detect/live/",
            "/dashboard/",
            "/detect/sessions/",
            "/detect/gallery/",
            "/about/",
        ):
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path).status_code, 200)

    def test_public_account_pages_are_not_available(self):
        for path in (
            "/accounts/register/",
            "/accounts/login/",
            "/accounts/profile/",
            "/accounts/password-reset/",
            "/accounts/password-change/",
        ):
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path).status_code, 404)

    def test_admin_login_remains_separate_from_public_navigation(self):
        response = self.client.get("/admin/login/")
        self.assertEqual(response.status_code, 200)

        home = self.client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertNotContains(home, "/admin/")
        self.assertNotContains(home, "Create account")
        self.assertNotContains(home, 'href="/accounts/login/"')

    def test_visitor_cookie_is_signed_http_only_and_lax(self):
        response = self.client.get("/")
        cookie = response.cookies["smart_vision_visitor"]

        self.assertEqual(cookie["httponly"], True)
        self.assertEqual(cookie["samesite"], "Lax")
        self.assertGreater(int(cookie["max-age"]), 0)


class UserProfileMediaTests(TestCase):
    def test_profile_image_rejects_unsupported_image_content(self):
        image_buffer = BytesIO()
        Image.new("RGB", (8, 8)).save(image_buffer, format="GIF")
        upload = SimpleUploadedFile("profile.gif", image_buffer.getvalue())

        with self.assertRaisesRegex(ValidationError, "JPEG, PNG, or WebP"):
            validate_profile_image(upload)

    def setUp(self):
        self.temp_media = tempfile.TemporaryDirectory()
        self.media_settings = override_settings(MEDIA_ROOT=self.temp_media.name)
        self.media_settings.enable()
        self.user = User.objects.create_user(
            username="profile-owner",
            password="SecurePass!2345",
        )

    def tearDown(self):
        self.media_settings.disable()
        self.temp_media.cleanup()

    def test_replacing_profile_image_removes_the_previous_file(self):
        profile = self.user.profile
        profile.profile_image = SimpleUploadedFile("old.jpg", b"old image")
        profile.save()
        storage = profile.profile_image.storage
        old_name = profile.profile_image.name

        profile.profile_image = SimpleUploadedFile("new.jpg", b"new image")
        profile.save()

        self.assertFalse(storage.exists(old_name))
        self.assertTrue(storage.exists(profile.profile_image.name))

    def test_deleting_profile_removes_its_image(self):
        profile = self.user.profile
        profile.profile_image = SimpleUploadedFile("profile.jpg", b"image")
        profile.save()
        storage = profile.profile_image.storage
        image_name = profile.profile_image.name

        profile.delete()

        self.assertFalse(storage.exists(image_name))
