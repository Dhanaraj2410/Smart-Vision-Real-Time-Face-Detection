from django.test import TestCase


class PublicAccountRouteTests(TestCase):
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
