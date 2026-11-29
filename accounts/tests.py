from datetime import timedelta

from django.core import mail
from django.contrib.auth import get_user_model
from django.test import TestCase, override_settings
from django.urls import reverse

User = get_user_model()


class AccountViewTests(TestCase):
    @override_settings(
        AXES_FAILURE_LIMIT=2,
        AXES_COOLOFF_TIME=timedelta(minutes=15),
    )
    def test_login_is_blocked_after_configured_failed_attempts(self):
        User.objects.create_user(
            username="throttled-user",
            email="throttled@example.com",
            password="SecurePass!2345",
        )
        login_url = reverse("accounts:login")

        first_failure = self.client.post(
            login_url,
            {"username": "throttled-user", "password": "wrong-password"},
            REMOTE_ADDR="192.0.2.10",
        )
        self.assertEqual(first_failure.status_code, 200)
        lockout_response = self.client.post(
            login_url,
            {"username": "throttled-user", "password": "wrong-password"},
            REMOTE_ADDR="192.0.2.10",
        )
        self.assertEqual(lockout_response.status_code, 429)

        blocked = self.client.post(
            login_url,
            {"username": "throttled-user", "password": "SecurePass!2345"},
            REMOTE_ADDR="192.0.2.10",
        )

        self.assertEqual(blocked.status_code, 429)

    @override_settings(
        AXES_FAILURE_LIMIT=2,
        AXES_COOLOFF_TIME=timedelta(minutes=15),
    )
    def test_successful_login_resets_failed_attempts(self):
        User.objects.create_user(
            username="reset-throttle",
            email="reset-throttle@example.com",
            password="SecurePass!2345",
        )
        login_url = reverse("accounts:login")
        self.client.post(
            login_url,
            {"username": "reset-throttle", "password": "wrong-password"},
            REMOTE_ADDR="192.0.2.11",
        )

        successful = self.client.post(
            login_url,
            {"username": "reset-throttle", "password": "SecurePass!2345"},
            REMOTE_ADDR="192.0.2.11",
        )

        self.assertRedirects(successful, reverse("dashboard:home"))
        self.client.logout()
        another_failure = self.client.post(
            login_url,
            {"username": "reset-throttle", "password": "wrong-password"},
            REMOTE_ADDR="192.0.2.11",
        )
        self.assertEqual(another_failure.status_code, 200)

    def test_registration_creates_profile_and_signs_user_in(self):
        response = self.client.post(
            reverse("accounts:register"),
            {
                "username": "vision-user",
                "email": "VISION@EXAMPLE.COM",
                "password1": "SecurePass!2345",
                "password2": "SecurePass!2345",
            },
        )

        self.assertRedirects(response, reverse("dashboard:home"))
        user = User.objects.get(username="vision-user")
        self.assertEqual(user.email, "vision@example.com")
        self.assertTrue(user.profile)
        self.assertEqual(int(self.client.session["_auth_user_id"]), user.pk)

    def test_profile_requires_a_recovery_email_and_normalizes_it(self):
        user = User.objects.create_user(
            username="profile-user",
            email="before@example.com",
            password="SecurePass!2345",
        )
        self.client.force_login(user)

        missing_email = self.client.post(
            reverse("accounts:profile"),
            {"username": "profile-user", "email": ""},
        )
        self.assertEqual(missing_email.status_code, 200)
        self.assertContains(missing_email, "This field is required")

        response = self.client.post(
            reverse("accounts:profile"),
            {
                "username": "profile-user",
                "email": "AFTER@EXAMPLE.COM",
                "media_retention_days": "30",
            },
        )

        self.assertRedirects(response, reverse("accounts:profile"))
        user.refresh_from_db()
        self.assertEqual(user.email, "after@example.com")
        self.assertEqual(user.profile.media_retention_days, 30)

    def test_profile_rejects_unsupported_media_retention_period(self):
        user = User.objects.create_user(
            username="retention-user",
            email="retention@example.com",
            password="SecurePass!2345",
        )
        self.client.force_login(user)

        response = self.client.post(
            reverse("accounts:profile"),
            {
                "username": "retention-user",
                "email": "retention@example.com",
                "media_retention_days": "7",
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Select a valid choice")
        user.profile.refresh_from_db()
        self.assertEqual(user.profile.media_retention_days, 0)

    def test_registration_rejects_case_insensitive_duplicate_email(self):
        User.objects.create_user(
            username="existing",
            email="person@example.com",
            password="SecurePass!2345",
        )

        response = self.client.post(
            reverse("accounts:register"),
            {
                "username": "another",
                "email": "PERSON@example.com",
                "password1": "SecurePass!2345",
                "password2": "SecurePass!2345",
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "already exists")
        self.assertEqual(User.objects.count(), 1)

    def test_profile_requires_login_and_logout_requires_post(self):
        profile_response = self.client.get(reverse("accounts:profile"))
        self.assertRedirects(
            profile_response,
            f"{reverse('accounts:login')}?next={reverse('accounts:profile')}",
        )

        user = User.objects.create_user(
            username="signed-in",
            email="signed@example.com",
            password="SecurePass!2345",
        )
        self.client.force_login(user)

        self.assertEqual(
            self.client.get(reverse("accounts:logout")).status_code,
            405,
        )
        self.assertRedirects(
            self.client.post(reverse("accounts:logout")),
            reverse("dashboard:home"),
        )

    def test_password_reset_uses_configured_email_backend(self):
        User.objects.create_user(
            username="reset-user",
            email="reset@example.com",
            password="SecurePass!2345",
        )

        response = self.client.post(
            reverse("accounts:password_reset"),
            {"email": "reset@example.com"},
        )

        self.assertRedirects(
            response,
            reverse("accounts:password_reset_done"),
        )

    @override_settings(EMAIL_BACKEND="django.core.mail.backends.locmem.EmailBackend")
    def test_password_reset_sends_an_account_recovery_link(self):
        User.objects.create_user(
            username="mail-user",
            email="mail@example.com",
            password="SecurePass!2345",
        )

        self.client.post(
            reverse("accounts:password_reset"),
            {"email": "mail@example.com"},
        )

        self.assertEqual(len(mail.outbox), 1)
        self.assertIn("/accounts/reset/", mail.outbox[0].body)

    def test_password_change_updates_the_authenticated_users_password(self):
        user = User.objects.create_user(
            username="password-user",
            email="password@example.com",
            password="SecurePass!2345",
        )
        self.client.force_login(user)

        response = self.client.post(
            reverse("accounts:password_change"),
            {
                "old_password": "SecurePass!2345",
                "new_password1": "EvenStrongerPass!9876",
                "new_password2": "EvenStrongerPass!9876",
            },
        )

        self.assertRedirects(
            response,
            reverse("accounts:password_change_done"),
        )
        user.refresh_from_db()
        self.assertTrue(user.check_password("EvenStrongerPass!9876"))
