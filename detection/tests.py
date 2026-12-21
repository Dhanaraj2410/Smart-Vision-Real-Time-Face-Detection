import asyncio
import csv
import json
import tempfile
import uuid
from datetime import timedelta
from fractions import Fraction
from io import BytesIO, StringIO
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from aiortc import MediaStreamTrack, RTCPeerConnection, RTCSessionDescription
from av import VideoFrame
import numpy as np
from PIL import Image
from django.conf import settings
from django.contrib.auth import get_user_model
from django.core.exceptions import ValidationError
from django.core.files.uploadedfile import SimpleUploadedFile
from django.core.signing import get_cookie_signer
from django.core.management import call_command
from django.test import AsyncClient, TestCase, TransactionTestCase, override_settings
from django.urls import reverse
from django.utils import timezone

from smart_vision.detector import VisionDetector
from .middleware import VisitorIdentityMiddleware
from .models import (
    DetectionRecord,
    DetectionResult,
    DetectionSession,
    SavedRecording,
    SavedScreenshot,
    VisitorIdentity,
)
from .processing import VisionFrameProcessor
from .streaming import (
    ProcessedVideoTrack,
    SessionMetrics,
    StreamOptions,
    active_sessions,
    pending_sessions,
    release_session_reservation,
    reserve_session_slot,
)

User = get_user_model()


def set_visitor_cookie(client, visitor_id):
    signer = get_cookie_signer(
        salt=(
            settings.VISITOR_COOKIE_NAME
            + VisitorIdentityMiddleware.cookie_salt
        ),
    )
    client.cookies[settings.VISITOR_COOKIE_NAME] = signer.sign(str(visitor_id))


class DetectionDataTests(TestCase):
    def setUp(self):
        self.visitor = VisitorIdentity.objects.create(visitor_id=uuid.uuid4())
        self.other_visitor = VisitorIdentity.objects.create(
            visitor_id=uuid.uuid4()
        )
        set_visitor_cookie(self.client, self.visitor.visitor_id)
        self.session = DetectionSession.objects.create(
            visitor=self.visitor,
            total_frames=10,
            total_face_detections=3,
            average_fps=20.0,
            status=DetectionSession.Status.COMPLETED,
        )
        self.other_session = DetectionSession.objects.create(
            visitor=self.other_visitor,
            total_frames=7,
            total_face_detections=99,
            average_fps=10.0,
            status=DetectionSession.Status.COMPLETED,
        )

    def test_live_page_exposes_face_eye_and_smile_counts(self):
        response = self.client.get(reverse("detection:live"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'id="faceCount"')
        self.assertContains(response, 'id="eyeCount"')
        self.assertContains(response, 'id="smileCount"')
        self.assertContains(response, 'id="peakFaceCount"')
        self.assertContains(response, 'id="framesProcessed"')

    def test_dashboard_aggregates_only_this_visitors_sessions(self):
        response = self.client.get(reverse("dashboard:home"))

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["session_count"], 1)
        self.assertEqual(response.context["total_faces"], 3)

    def test_dashboard_compares_two_sessions_owned_by_this_visitor(self):
        second_session = DetectionSession.objects.create(
            visitor=self.visitor,
            total_frames=24,
            total_face_detections=11,
            max_faces=3,
            average_fps=15.5,
            eye_detection_frames=7,
            smile_detection_frames=2,
            status=DetectionSession.Status.COMPLETED,
        )

        response = self.client.get(
            reverse("dashboard:home"),
            {
                "compare": "1",
                "first_session": self.session.pk,
                "second_session": second_session.pk,
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.context["comparison_sessions"],
            (self.session, second_session),
        )
        self.assertEqual(
            response.context["comparison_deltas"]["total_face_detections"],
            8,
        )
        self.assertEqual(
            response.context["comparison_deltas"]["average_fps"],
            -4.5,
        )
        self.assertContains(response, "Frames with eye detections")
        self.assertContains(response, "15.5")

    def test_dashboard_comparison_rejects_sessions_from_another_visitor(self):
        response = self.client.get(
            reverse("dashboard:home"),
            {
                "compare": "1",
                "first_session": self.session.pk,
                "second_session": self.other_session.pk,
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertIsNone(response.context["comparison_sessions"])
        self.assertTrue(response.context["comparison_form"].errors)

    def test_dashboard_comparison_requires_two_different_sessions(self):
        response = self.client.get(
            reverse("dashboard:home"),
            {
                "compare": "1",
                "first_session": self.session.pk,
                "second_session": self.session.pk,
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertIsNone(response.context["comparison_sessions"])
        self.assertIn(
            "Choose two different sessions to compare.",
            response.context["comparison_form"].non_field_errors(),
        )

    def test_dashboard_comparison_requires_both_session_selections(self):
        response = self.client.get(
            reverse("dashboard:home"),
            {"compare": "1"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertIsNone(response.context["comparison_sessions"])
        self.assertIn(
            "Choose two sessions to compare.",
            response.context["comparison_form"].non_field_errors(),
        )

    def test_history_status_filter_is_scoped_to_this_visitor(self):
        active = DetectionSession.objects.create(
            visitor=self.visitor,
            status=DetectionSession.Status.ACTIVE,
        )
        DetectionSession.objects.create(
            visitor=self.other_visitor,
            status=DetectionSession.Status.ACTIVE,
        )

        response = self.client.get(
            reverse("detection:history"),
            {"status": DetectionSession.Status.ACTIVE},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            list(response.context["sessions"].values_list("pk", flat=True)),
            [active.pk],
        )

    def test_history_rejects_an_unknown_status_filter(self):
        response = self.client.get(
            reverse("detection:history"),
            {"status": "suspended"},
        )

        self.assertEqual(response.status_code, 400)
        self.assertFalse(response.context["sessions"].exists())

    def test_history_explains_when_filters_match_no_sessions(self):
        response = self.client.get(
            reverse("detection:history"),
            {"status": DetectionSession.Status.ACTIVE},
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "No sessions match these filters.")
        self.assertContains(response, "Clear filters")

    def test_history_date_range_summarizes_only_matching_visitor_sessions(self):
        old_session = DetectionSession.objects.create(
            visitor=self.visitor,
            total_face_detections=100,
            average_fps=5.0,
        )
        DetectionSession.objects.filter(pk=old_session.pk).update(
            started_at=timezone.now() - timedelta(days=8)
        )
        today = timezone.localdate()
        response = self.client.get(
            reverse("detection:history"),
            {
                "start_date": (today - timedelta(days=3)).isoformat(),
                "end_date": today.isoformat(),
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["range_summary"]["session_count"], 1)
        self.assertEqual(response.context["range_summary"]["face_detections"], 3)
        self.assertEqual(response.context["range_summary"]["average_fps"], 20.0)
        self.assertEqual(
            list(response.context["sessions"].values_list("pk", flat=True)),
            [self.session.pk],
        )

    def test_history_rejects_invalid_date_ranges(self):
        today = timezone.localdate()

        response = self.client.get(
            reverse("detection:history"),
            {
                "start_date": today.isoformat(),
                "end_date": (today - timedelta(days=1)).isoformat(),
            },
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("end_date", response.context["filter_form"].errors)

    def test_history_paginates_visitor_scoped_filtered_sessions(self):
        DetectionSession.objects.bulk_create(
            [
                DetectionSession(
                    visitor=self.visitor,
                    status=DetectionSession.Status.COMPLETED,
                )
                for _ in range(25)
            ]
        )
        first_page = self.client.get(
            reverse("detection:history"),
            {"status": DetectionSession.Status.COMPLETED, "page": 1},
        )
        second_page = self.client.get(
            reverse("detection:history"),
            {"status": DetectionSession.Status.COMPLETED, "page": 2},
        )

        self.assertEqual(first_page.context["page_obj"].paginator.count, 26)
        self.assertEqual(len(first_page.context["sessions"]), 25)
        self.assertEqual(second_page.context["page_obj"].number, 2)
        self.assertEqual(len(second_page.context["sessions"]), 1)
        self.assertEqual(
            second_page.context["sessions"][0].visitor_id,
            self.visitor.pk,
        )
        self.assertContains(first_page, "status=completed&amp;page=2")

    def test_history_orders_by_selected_metric_with_deterministic_results(self):
        fewer_faces = DetectionSession.objects.create(
            visitor=self.visitor,
            total_face_detections=1,
        )
        more_faces = DetectionSession.objects.create(
            visitor=self.visitor,
            total_face_detections=50,
        )
        response = self.client.get(
            reverse("detection:history"),
            {"order": "faces"},
        )

        self.assertEqual(response.status_code, 200)
        sessions = list(response.context["sessions"])
        self.assertEqual(sessions[0].pk, more_faces.pk)
        self.assertEqual(sessions[-1].pk, fewer_faces.pk)

    def test_session_detail_does_not_disclose_another_visitors_session(self):
        response = self.client.get(
            reverse(
                "detection:session_detail",
                args=(self.other_session.session_id,),
            )
        )

        self.assertEqual(response.status_code, 404)

    def test_session_detail_paginates_detection_samples(self):
        DetectionRecord.objects.bulk_create(
            [
                DetectionRecord(session=self.session, face_count=index)
                for index in range(51)
            ]
        )

        response = self.client.get(
            reverse(
                "detection:session_detail",
                args=(self.session.session_id,),
            ),
            {"records_page": "2"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["records_page"].number, 2)
        self.assertEqual(len(response.context["records"]), 1)

    def test_csv_export_is_scoped_to_the_visitor(self):
        own_export = self.client.get(
            reverse(
                "detection:export_session_csv",
                args=(self.session.session_id,),
            )
        )
        foreign_export = self.client.get(
            reverse(
                "detection:export_session_csv",
                args=(self.other_session.session_id,),
            )
        )

        self.assertEqual(own_export.status_code, 200)
        self.assertTrue(own_export.content.startswith(b"\xef\xbb\xbf"))
        self.assertIn("Total face detections,3", own_export.content.decode())
        self.assertEqual(foreign_export.status_code, 404)

    def test_session_json_export_contains_metrics_and_samples(self):
        DetectionRecord.objects.create(
            session=self.session,
            face_count=2,
            eye_count=1,
            smile_count=1,
        )

        response = self.client.get(
            reverse(
                "detection:export_session_json",
                args=(self.session.session_id,),
            )
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn(
            f"smart-vision-{self.session.session_id}.json",
            response["Content-Disposition"],
        )
        payload = json.loads(response.content)
        session_data = payload["session"]
        self.assertEqual(payload["schema_version"], 1)
        self.assertEqual(session_data["session_id"], str(self.session.session_id))
        self.assertEqual(session_data["metrics"]["total_face_detections"], 3)
        self.assertEqual(session_data["samples"][0]["face_count"], 2)
        self.assertEqual(session_data["samples"][0]["eye_count"], 1)
        self.assertEqual(session_data["samples"][0]["smile_count"], 1)

    def test_session_json_export_is_scoped_to_the_visitor(self):
        response = self.client.get(
            reverse(
                "detection:export_session_json",
                args=(self.other_session.session_id,),
            )
        )

        self.assertEqual(response.status_code, 404)

    def test_session_json_export_contains_tracked_detections(self):
        DetectionResult.objects.create(
            session=self.session,
            frame_index=4,
            track_id=2,
            bbox_x=10,
            bbox_y=20,
            bbox_w=30,
            bbox_h=40,
            confidence=0.875,
            eye_count=2,
            smile_count=1,
            landmarks_json=[[1, 2], [3, 4]],
        )

        response = self.client.get(
            reverse(
                "detection:export_session_json",
                args=(self.session.session_id,),
            )
        )

        payload = json.loads(response.content)
        detection = payload["session"]["detection_results"][0]
        self.assertEqual(detection["frame_index"], 4)
        self.assertEqual(detection["track_id"], 2)
        self.assertEqual(detection["bbox"], {"x": 10, "y": 20, "width": 30, "height": 40})
        self.assertEqual(detection["confidence"], 0.875)
        self.assertEqual(detection["eye_count"], 2)
        self.assertEqual(detection["smile_count"], 1)
        self.assertEqual(detection["landmarks"], [[1, 2], [3, 4]])

    def test_history_csv_exports_only_filtered_visitor_sessions(self):
        response = self.client.get(
            reverse("detection:export_history_csv"),
            {"status": DetectionSession.Status.COMPLETED},
        )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.content.startswith(b"\xef\xbb\xbf"))
        rows = list(csv.reader(response.content.decode("utf-8-sig").splitlines()))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1][0], str(self.session.session_id))
        self.assertIn("Frames with eye detections", rows[0])
        self.assertIn("Frames with smile-pattern detections", rows[0])
        self.assertNotIn(str(self.other_session.session_id), response.content.decode())

    def test_history_csv_rejects_invalid_filters(self):
        response = self.client.get(
            reverse("detection:export_history_csv"),
            {"status": "unknown"},
        )

        self.assertEqual(response.status_code, 400)

    def test_history_json_exports_only_filtered_visitor_sessions(self):
        response = self.client.get(
            reverse("detection:export_history_json"),
            {"status": DetectionSession.Status.COMPLETED},
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn("smart-vision-session-history.json", response["Content-Disposition"])
        payload = json.loads(response.content)
        self.assertEqual(payload["schema_version"], 1)
        self.assertEqual(payload["session_count"], 1)
        self.assertEqual(
            payload["sessions"][0]["session_id"],
            str(self.session.session_id),
        )
        self.assertNotIn(
            str(self.other_session.session_id),
            response.content.decode(),
        )

    def test_history_json_rejects_invalid_filters(self):
        response = self.client.get(
            reverse("detection:export_history_json"),
            {"status": "unknown"},
        )

        self.assertEqual(response.status_code, 400)

    def test_completed_session_can_be_deleted_but_active_session_cannot(self):
        active = DetectionSession.objects.create(
            visitor=self.visitor,
            status=DetectionSession.Status.ACTIVE,
        )

        blocked = self.client.post(
            reverse("detection:delete_session", args=(active.session_id,))
        )

        self.assertRedirects(
            blocked,
            reverse("detection:session_detail", args=(active.session_id,)),
        )
        self.assertTrue(
            DetectionSession.objects.filter(pk=active.pk).exists()
        )

        deleted = self.client.post(
            reverse("detection:delete_session", args=(self.session.session_id,))
        )

        self.assertRedirects(deleted, reverse("detection:history"))
        self.assertFalse(
            DetectionSession.objects.filter(pk=self.session.pk).exists()
        )

    def test_stale_session_cleanup_only_marks_old_active_sessions_failed(self):
        stale = DetectionSession.objects.create(
            visitor=self.visitor,
            status=DetectionSession.Status.ACTIVE,
        )
        recent = DetectionSession.objects.create(
            visitor=self.visitor,
            status=DetectionSession.Status.ACTIVE,
        )
        DetectionSession.objects.filter(pk=stale.pk).update(
            started_at=timezone.now() - timedelta(hours=25)
        )

        call_command(
            "close_stale_sessions",
            older_than_minutes=1440,
            stdout=StringIO(),
        )

        stale.refresh_from_db()
        recent.refresh_from_db()
        self.assertEqual(stale.status, DetectionSession.Status.FAILED)
        self.assertEqual(recent.status, DetectionSession.Status.ACTIVE)

    def test_assets_reject_a_session_owned_by_another_visitor(self):
        image_bytes = self._jpeg_bytes()
        screenshot = SimpleUploadedFile(
            "capture.jpg",
            image_bytes,
            content_type="image/jpeg",
        )

        response = self.client.post(
            reverse("detection:upload_screenshot"),
            {
                "session_id": str(self.other_session.session_id),
                "image": screenshot,
            },
        )

        self.assertEqual(response.status_code, 404)

    def test_model_rejects_cross_visitor_screenshot_link(self):
        screenshot = SavedScreenshot(
            visitor=self.other_visitor,
            session=self.session,
            image="screenshots/other/capture.jpg",
        )

        with self.assertRaises(ValidationError):
            screenshot.clean()

    @staticmethod
    def _jpeg_bytes():
        buffer = BytesIO()
        Image.new("RGB", (8, 8), color="blue").save(buffer, format="JPEG")
        return buffer.getvalue()


class ScreenshotUploadTests(TestCase):
    def setUp(self):
        self.temp_media = tempfile.TemporaryDirectory()
        self.media_settings = override_settings(MEDIA_ROOT=self.temp_media.name)
        self.media_settings.enable()
        self.visitor = VisitorIdentity.objects.create(visitor_id=uuid.uuid4())
        set_visitor_cookie(self.client, self.visitor.visitor_id)
        self.session = DetectionSession.objects.create(visitor=self.visitor)

    def tearDown(self):
        self.media_settings.disable()
        self.temp_media.cleanup()

    def test_screenshot_is_saved_and_only_available_to_its_owner(self):
        buffer = BytesIO()
        Image.new("RGB", (8, 8), color="green").save(buffer, format="JPEG")
        upload = SimpleUploadedFile(
            "capture.jpg",
            buffer.getvalue(),
            content_type="image/jpeg",
        )

        response = self.client.post(
            reverse("detection:upload_screenshot"),
            {"session_id": str(self.session.session_id), "image": upload},
        )

        self.assertEqual(response.status_code, 201)
        screenshot = SavedScreenshot.objects.get(pk=response.json()["id"])
        self.assertTrue(screenshot.image.storage.exists(screenshot.image.name))
        file_response = self.client.get(
            reverse("detection:screenshot_file", args=(screenshot.pk,))
        )
        self.assertEqual(file_response.status_code, 200)
        self.assertEqual(
            file_response["Cache-Control"],
            "private, no-store, max-age=0",
        )
        self.assertEqual(file_response["X-Content-Type-Options"], "nosniff")
        self.assertEqual(
            file_response["Cross-Origin-Resource-Policy"],
            "same-origin",
        )
        file_response.close()

        other = VisitorIdentity.objects.create(
            visitor_id=uuid.uuid4(),
        )
        set_visitor_cookie(self.client, other.visitor_id)
        self.assertEqual(
            self.client.get(
                reverse("detection:screenshot_file", args=(screenshot.pk,))
            ).status_code,
            404,
        )
        file_storage = screenshot.image.storage
        file_name = screenshot.image.name
        self.session.delete()
        self.assertFalse(file_storage.exists(file_name))

    def test_recordings_are_served_with_private_security_headers(self):
        recording = SavedRecording.objects.create(
            visitor=self.visitor,
            session=self.session,
            video=SimpleUploadedFile(
                "capture.webm",
                b"\x1a\x45\xdf\xa3test-video",
            ),
            duration_seconds=2,
        )

        response = self.client.get(
            reverse("detection:recording_file", args=(recording.pk,))
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response["Cache-Control"],
            "private, no-store, max-age=0",
        )
        self.assertEqual(response["X-Content-Type-Options"], "nosniff")
        self.assertEqual(
            response["Cross-Origin-Resource-Policy"],
            "same-origin",
        )
        response.close()

    def test_deleting_media_removes_its_file_once(self):
        screenshot = SavedScreenshot.objects.create(
            visitor=self.visitor,
            session=self.session,
            image=SimpleUploadedFile(
                "capture.jpg",
                b"image",
            ),
        )
        storage = screenshot.image.storage
        image_name = screenshot.image.name

        with patch.object(storage, "delete", wraps=storage.delete) as delete_file:
            response = self.client.post(
                reverse("detection:delete_screenshot", args=(screenshot.pk,))
            )

        self.assertEqual(response.status_code, 302)
        delete_file.assert_called_once_with(image_name)
        self.assertFalse(storage.exists(image_name))

    def test_invalid_recording_bytes_are_rejected(self):
        from .forms import RecordingUploadForm

        form = RecordingUploadForm(
            data={
                "session_id": str(self.session.session_id),
                "duration_seconds": 4,
            },
            files={
                "video": SimpleUploadedFile(
                    "fake.webm",
                    b"not a video",
                    content_type="video/webm",
                )
            },
        )

        self.assertFalse(form.is_valid())

    def test_screenshot_rejects_excessive_total_pixel_count(self):
        from .validators import validate_screenshot

        upload = SimpleUploadedFile("large.jpg", b"image")
        image = SimpleNamespace(
            format="JPEG",
            width=5001,
            height=5000,
            verify=lambda: None,
        )
        image_context = MagicMock()
        image_context.__enter__.return_value = image
        image_context.__exit__.return_value = False

        with patch("detection.validators.Image.open", return_value=image_context):
            with self.assertRaisesRegex(ValidationError, "dimensions are too large"):
                validate_screenshot(upload)


class VisitorGalleryTests(TestCase):
    def test_gallery_saves_browser_scoped_retention_preference(self):
        response = self.client.get(reverse("detection:gallery"))
        visitor_id = response.wsgi_request.visitor_id

        saved = self.client.post(
            reverse("detection:gallery"),
            {"media_retention_days": "30"},
        )

        self.assertRedirects(saved, reverse("detection:gallery"))
        visitor = VisitorIdentity.objects.get(visitor_id=visitor_id)
        self.assertEqual(visitor.media_retention_days, 30)

    def test_gallery_paginates_screenshots_and_recordings_independently(self):
        with tempfile.TemporaryDirectory() as media_root:
            with override_settings(MEDIA_ROOT=media_root):
                initial_response = self.client.get(reverse("detection:gallery"))
                visitor, _ = VisitorIdentity.objects.get_or_create(
                    visitor_id=initial_response.wsgi_request.visitor_id
                )
                session = DetectionSession.objects.create(visitor=visitor)
                for _ in range(13):
                    SavedScreenshot.objects.create(
                        visitor=visitor,
                        session=session,
                        image=SimpleUploadedFile("capture.png", b"image"),
                    )
                    SavedRecording.objects.create(
                        visitor=visitor,
                        session=session,
                        video=SimpleUploadedFile("capture.webm", b"video"),
                        duration_seconds=1,
                    )

                response = self.client.get(
                    reverse("detection:gallery"),
                    {"screenshots_page": "2", "recordings_page": "2"},
                )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["screenshots_page"].number, 2)
        self.assertEqual(response.context["recordings_page"].number, 2)
        self.assertEqual(len(response.context["screenshots"]), 1)
        self.assertEqual(len(response.context["recordings"]), 1)


class ExpiredMediaCleanupTests(TestCase):
    def setUp(self):
        self.temp_media = tempfile.TemporaryDirectory()
        self.media_settings = override_settings(MEDIA_ROOT=self.temp_media.name)
        self.media_settings.enable()
        self.user = User.objects.create_user(
            username="retention-owner",
            email="retention-owner@example.com",
            password="SecurePass!2345",
        )
        self.user.profile.media_retention_days = 30
        self.user.profile.save(update_fields=["media_retention_days"])
        self.session = DetectionSession.objects.create(
            user=self.user,
            status=DetectionSession.Status.COMPLETED,
        )
        self.active_session = DetectionSession.objects.create(
            user=self.user,
            status=DetectionSession.Status.ACTIVE,
        )
        self.screenshot = self._screenshot(self.session)
        self.recording = SavedRecording.objects.create(
            user=self.user,
            session=self.session,
            video=SimpleUploadedFile("clip.webm", b"video"),
            duration_seconds=3,
        )
        self.active_screenshot = self._screenshot(self.active_session)
        old_date = timezone.now() - timedelta(days=31)
        SavedScreenshot.objects.filter(
            pk__in=(self.screenshot.pk, self.active_screenshot.pk)
        ).update(created_at=old_date)
        SavedRecording.objects.filter(pk=self.recording.pk).update(
            created_at=old_date
        )

    def tearDown(self):
        self.media_settings.disable()
        self.temp_media.cleanup()

    def test_cleanup_defaults_to_a_non_destructive_dry_run(self):
        output = StringIO()

        call_command("cleanup_expired_media", stdout=output)

        self.assertIn(
            "Would delete 1 screenshot(s) and 1 recording(s)",
            output.getvalue(),
        )
        self.assertTrue(SavedScreenshot.objects.filter(pk=self.screenshot.pk).exists())
        self.assertTrue(SavedRecording.objects.filter(pk=self.recording.pk).exists())

    def test_execute_removes_expired_media_but_keeps_active_and_manual_media(self):
        manual_user = User.objects.create_user(
            username="manual-retention",
            email="manual-retention@example.com",
            password="SecurePass!2345",
        )
        manual_session = DetectionSession.objects.create(
            user=manual_user,
            status=DetectionSession.Status.COMPLETED,
        )
        manual_screenshot = self._screenshot(manual_session)
        SavedScreenshot.objects.filter(pk=manual_screenshot.pk).update(
            created_at=timezone.now() - timedelta(days=400)
        )
        expired_storage = self.screenshot.image.storage
        expired_name = self.screenshot.image.name
        output = StringIO()

        call_command("cleanup_expired_media", execute=True, stdout=output)

        self.assertFalse(
            SavedScreenshot.objects.filter(pk=self.screenshot.pk).exists()
        )
        self.assertFalse(
            SavedRecording.objects.filter(pk=self.recording.pk).exists()
        )
        self.assertTrue(
            SavedScreenshot.objects.filter(pk=self.active_screenshot.pk).exists()
        )
        self.assertTrue(
            SavedScreenshot.objects.filter(pk=manual_screenshot.pk).exists()
        )
        self.assertTrue(DetectionSession.objects.filter(pk=self.session.pk).exists())
        self.assertFalse(expired_storage.exists(expired_name))

    def test_user_id_option_never_removes_another_users_expired_media(self):
        other_user = User.objects.create_user(
            username="other-retention",
            email="other-retention@example.com",
            password="SecurePass!2345",
        )
        other_user.profile.media_retention_days = 30
        other_user.profile.save(update_fields=["media_retention_days"])
        other_session = DetectionSession.objects.create(
            user=other_user,
            status=DetectionSession.Status.COMPLETED,
        )
        other_screenshot = self._screenshot(other_session)
        SavedScreenshot.objects.filter(pk=other_screenshot.pk).update(
            created_at=timezone.now() - timedelta(days=31)
        )

        call_command(
            "cleanup_expired_media",
            user_id=self.user.pk,
            execute=True,
            stdout=StringIO(),
        )

        self.assertFalse(
            SavedScreenshot.objects.filter(pk=self.screenshot.pk).exists()
        )
        self.assertTrue(
            SavedScreenshot.objects.filter(pk=other_screenshot.pk).exists()
        )

    def test_visitor_retention_cleans_only_that_visitors_expired_media(self):
        visitor = VisitorIdentity.objects.create(
            visitor_id=uuid.uuid4(),
            media_retention_days=30,
        )
        other_visitor = VisitorIdentity.objects.create(
            visitor_id=uuid.uuid4(),
            media_retention_days=30,
        )
        session = DetectionSession.objects.create(
            visitor=visitor,
            status=DetectionSession.Status.COMPLETED,
        )
        other_session = DetectionSession.objects.create(
            visitor=other_visitor,
            status=DetectionSession.Status.COMPLETED,
        )
        screenshot = self._visitor_screenshot(session)
        other_screenshot = self._visitor_screenshot(other_session)
        cutoff_date = timezone.now() - timedelta(days=31)
        SavedScreenshot.objects.filter(
            pk__in=(screenshot.pk, other_screenshot.pk)
        ).update(created_at=cutoff_date)

        call_command(
            "cleanup_expired_media",
            visitor_id=visitor.visitor_id,
            execute=True,
            stdout=StringIO(),
        )

        self.assertFalse(SavedScreenshot.objects.filter(pk=screenshot.pk).exists())
        self.assertTrue(
            SavedScreenshot.objects.filter(pk=other_screenshot.pk).exists()
        )

    def _screenshot(self, session):
        buffer = BytesIO()
        Image.new("RGB", (8, 8), color="purple").save(buffer, format="JPEG")
        return SavedScreenshot.objects.create(
            user=session.user,
            session=session,
            image=SimpleUploadedFile("capture.jpg", buffer.getvalue()),
        )

    @staticmethod
    def _visitor_screenshot(session):
        buffer = BytesIO()
        Image.new("RGB", (8, 8), color="purple").save(buffer, format="JPEG")
        return SavedScreenshot.objects.create(
            visitor=session.visitor,
            session=session,
            image=SimpleUploadedFile("capture.jpg", buffer.getvalue()),
        )


class VideoProcessingTests(TestCase):
    def test_frame_processor_preserves_dimensions_and_detection_options(self):
        class FakeDetector:
            def __init__(self):
                self.options = None

            def analyze(self, frame, detect_eyes, detect_smiles):
                self.options = (detect_eyes, detect_smiles)
                return [
                    {
                        "box": (20, 20, 100, 100),
                        "eyes": [(20, 25, 20, 10)],
                        "smiles": [(30, 20, 25, 12)],
                    }
                ]

        detector = FakeDetector()
        processor = VisionFrameProcessor(detector)
        frame = np.zeros((160, 240, 3), dtype=np.uint8)

        rendered, stats = processor.process(
            frame,
            faces_enabled=True,
            eyes_enabled=False,
            smiles_enabled=True,
            privacy_enabled=True,
        )

        self.assertEqual(rendered.shape, frame.shape)
        self.assertEqual(detector.options, (False, True))
        self.assertEqual(stats["face_count"], 1)
        self.assertEqual(stats["eye_count"], 1)
        self.assertEqual(stats["smile_count"], 1)
        self.assertGreater(stats["fps"], 0)

        _, disabled_stats = processor.process(
            frame,
            faces_enabled=False,
            eyes_enabled=False,
            smiles_enabled=False,
            privacy_enabled=False,
        )

        self.assertEqual(disabled_stats["face_count"], 0)
        self.assertEqual(disabled_stats["eye_count"], 0)
        self.assertEqual(disabled_stats["smile_count"], 0)

    def test_detector_falls_back_to_eyeglasses_cascade_when_needed(self):
        class FakeCascade:
            def __init__(self, detections):
                self.detections = detections
                self.calls = 0

            def detectMultiScale(self, _frame, **_options):
                self.calls += 1
                return self.detections

        detector = VisionDetector()
        detector.face = FakeCascade([(10, 10, 80, 80)])
        detector.eye = FakeCascade([])
        detector.eye_with_glasses = FakeCascade([(20, 20, 12, 12)])
        detector.smile = FakeCascade([])

        results = detector.analyze(
            np.zeros((120, 120, 3), dtype=np.uint8),
            detect_eyes=True,
            detect_smiles=False,
        )

        self.assertEqual(results[0]["eyes"], [(20, 20, 12, 12)])
        self.assertEqual(detector.eye.calls, 1)
        self.assertEqual(detector.eye_with_glasses.calls, 1)

    def test_detector_falls_back_to_alternate_frontal_face_cascade(self):
        class FakeCascade:
            def __init__(self, detections):
                self.detections = detections
                self.calls = 0

            def detectMultiScale(self, _frame, **_options):
                self.calls += 1
                return self.detections

        detector = VisionDetector()
        detector.face = FakeCascade([])
        detector.alternate_face = FakeCascade([(10, 10, 80, 80)])
        detector.eye = FakeCascade([])
        detector.eye_with_glasses = FakeCascade([])
        detector.smile = FakeCascade([])

        results = detector.analyze(
            np.zeros((120, 120, 3), dtype=np.uint8),
            detect_eyes=False,
            detect_smiles=False,
        )

        self.assertEqual(results[0]["box"], (10, 10, 80, 80))
        self.assertEqual(detector.alternate_face.calls, 1)

    def test_aggregate_metrics_count_feature_frames_once(self):
        metrics = SessionMetrics()
        metrics.update({"face_count": 2, "eye_count": 3, "smile_count": 1})
        metrics.update({"face_count": 1, "eye_count": 0, "smile_count": 0})

        snapshot = metrics.snapshot()

        self.assertEqual(snapshot["total_frames"], 2)
        self.assertEqual(snapshot["total_face_detections"], 3)
        self.assertEqual(snapshot["eye_detection_frames"], 1)
        self.assertEqual(snapshot["smile_detection_frames"], 1)

    def test_live_stats_include_peak_faces_and_processed_frames(self):
        class FakeChannel:
            readyState = "open"

            def send(self, message):
                self.message = json.loads(message)

        channel = FakeChannel()
        track = SimpleNamespace(
            session=SimpleNamespace(
                options=SimpleNamespace(data_channel=channel),
            ),
            last_stats_sent=0.0,
        )
        stats = {
            "face_count": 1,
            "eye_count": 2,
            "smile_count": 1,
            "max_faces": 3,
            "total_frames": 120,
            "average_fps": 12.34,
        }

        async def send_stats():
            ProcessedVideoTrack._send_stats(track, stats)

        asyncio.run(send_stats())

        self.assertEqual(channel.message["peak_faces"], 3)
        self.assertEqual(channel.message["frames_processed"], 120)

    def test_paused_privacy_mode_still_processes_faces_for_blurring(self):
        frame = VideoFrame.from_ndarray(
            np.zeros((16, 16, 3), dtype=np.uint8),
            format="bgr24",
        )
        frame.pts = 0
        frame.time_base = Fraction(1, 30)

        class FakeSource:
            async def recv(self):
                return frame

        class FakeProcessor:
            def __init__(self):
                self.options = None

            def process(
                self,
                source,
                faces_enabled,
                eyes_enabled,
                smiles_enabled,
                privacy_enabled,
            ):
                self.options = (
                    faces_enabled,
                    eyes_enabled,
                    smiles_enabled,
                    privacy_enabled,
                )
                return np.full_like(source, 127), {}

        processor = FakeProcessor()
        source = FakeSource()
        session = SimpleNamespace(
            options=SimpleNamespace(
                paused=True,
                privacy_enabled=True,
                faces_enabled=False,
                eyes_enabled=True,
                smiles_enabled=True,
                data_channel=None,
            ),
            metrics=SimpleNamespace(snapshot=lambda: {}),
            processor=processor,
        )

        async def receive():
            with patch("detection.streaming.relay.subscribe", return_value=source):
                track = ProcessedVideoTrack(source, session)
                return await track.recv()

        result = asyncio.run(receive())

        self.assertEqual(processor.options, (True, False, False, True))
        np.testing.assert_array_equal(
            result.to_ndarray(format="bgr24"),
            np.full((16, 16, 3), 127, dtype=np.uint8),
        )

    def test_controls_ignore_non_boolean_values(self):
        options = StreamOptions()

        accepted = options.update(
            {
                "type": "settings",
                "faces_enabled": False,
                "eyes_enabled": False,
                "smiles_enabled": "false",
                "paused": True,
            }
        )

        self.assertTrue(accepted)
        self.assertFalse(options.faces_enabled)
        self.assertFalse(options.eyes_enabled)
        self.assertTrue(options.smiles_enabled)
        self.assertTrue(options.paused)
        self.assertEqual(options.settings_version, 1)

    def test_send_stats_ignores_closing_data_channel_error(self):
        from aiortc.exceptions import InvalidStateError

        class ClosingChannel:
            readyState = "open"

            def send(self, _message):
                raise InvalidStateError("Data channel is not open")

        track = SimpleNamespace(
            session=SimpleNamespace(
                options=SimpleNamespace(data_channel=ClosingChannel()),
            ),
            last_stats_sent=0.0,
        )
        stats = {
            "face_count": 1,
            "eye_count": 0,
            "smile_count": 0,
            "max_faces": 1,
            "total_frames": 1,
            "average_fps": 10.0,
        }

        async def send_stats():
            ProcessedVideoTrack._send_stats(track, stats)

        asyncio.run(send_stats())
        self.assertEqual(track.last_stats_sent, 0.0)

    def test_frame_processor_scales_large_frames_to_even_dimensions(self):
        class EmptyDetector:
            def analyze(self, frame, detect_eyes, detect_smiles):
                return []

        processor = VisionFrameProcessor(EmptyDetector())
        frame = np.zeros((721, 1281, 3), dtype=np.uint8)

        rendered, _ = processor.process(
            frame,
            faces_enabled=True,
            eyes_enabled=False,
            smiles_enabled=False,
            privacy_enabled=False,
        )

        self.assertEqual(rendered.shape[0] % 2, 0)
        self.assertEqual(rendered.shape[1] % 2, 0)
        self.assertLessEqual(max(rendered.shape[:2]), 960)

    @override_settings(
        WEBRTC_MAX_SESSIONS=1,
        WEBRTC_MAX_SESSIONS_PER_USER=1,
    )
    def test_active_stream_capacity_is_reserved_and_released(self):
        async def reserve_twice():
            reservation = await reserve_session_slot(500)
            blocked = await reserve_session_slot(500)
            return reservation, blocked

        reservation, blocked = asyncio.run(reserve_twice())
        self.assertIsNotNone(reservation)
        self.assertIsNone(blocked)
        release_session_reservation(reservation)
        self.assertNotIn(reservation, pending_sessions)
        self.assertEqual(len(active_sessions), 0)


class WebRTCRequestTests(TransactionTestCase):
    def test_offer_rejects_an_invalid_offer_without_login(self):
        async def make_request():
            return await AsyncClient().post(
                reverse("detection:webrtc_offer"),
                data='{"type":"offer","sdp":"invalid"}',
                content_type="application/json",
            )

        response = asyncio.run(make_request())

        self.assertEqual(response.status_code, 400)

    def test_offer_rejects_malformed_payload_without_login(self):
        async def make_request():
            return await AsyncClient().post(
                reverse("detection:webrtc_offer"),
                data="{",
                content_type="application/json",
            )

        response = asyncio.run(make_request())

        self.assertEqual(response.status_code, 400)

    def test_offer_rejects_wsgi_requests_with_asgi_guidance(self):
        response = self.client.post(
            reverse("detection:webrtc_offer"),
            data=json.dumps({"type": "offer", "sdp": "v=0"}),
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 503)
        self.assertIn("ASGI", response.json()["error"])

    @override_settings(WEBRTC_STUN_SERVER="", WEBRTC_TURN_SERVER="")
    def test_synthetic_video_completes_webrtc_offer_and_returns_processed_frames(self):
        async def run_exchange():
            client = AsyncClient()
            peer = RTCPeerConnection()
            remote_track = asyncio.get_running_loop().create_future()

            class SyntheticVideoTrack(MediaStreamTrack):
                kind = "video"

                def __init__(self):
                    super().__init__()
                    self.frame_number = 0

                async def recv(self):
                    await asyncio.sleep(0.03)
                    frame = VideoFrame.from_ndarray(
                        np.zeros((120, 160, 3), dtype=np.uint8),
                        format="bgr24",
                    )
                    frame.pts = self.frame_number * 3000
                    frame.time_base = Fraction(1, 90000)
                    self.frame_number += 1
                    return frame

            @peer.on("track")
            def on_track(track):
                if not remote_track.done():
                    remote_track.set_result(track)

            peer.addTrack(SyntheticVideoTrack())
            peer.createDataChannel("controls")
            await peer.setLocalDescription(await peer.createOffer())
            response = await client.post(
                reverse("detection:webrtc_offer"),
                data=json.dumps(
                    {
                        "type": peer.localDescription.type,
                        "sdp": peer.localDescription.sdp,
                    }
                ),
                content_type="application/json",
            )
            self.assertEqual(response.status_code, 200, response.content)
            answer = response.json()
            await peer.setRemoteDescription(
                RTCSessionDescription(
                    sdp=answer["sdp"],
                    type=answer["type"],
                )
            )
            incoming_track = await asyncio.wait_for(remote_track, timeout=10)
            received_frame = await asyncio.wait_for(
                incoming_track.recv(),
                timeout=10,
            )
            self.assertEqual(received_frame.width, 160)
            self.assertEqual(received_frame.height, 120)

            close_response = await client.post(
                reverse(
                    "detection:close_session",
                    args=(answer["session_id"],),
                )
            )
            self.assertEqual(close_response.status_code, 200)
            await peer.close()
            return answer["session_id"]

        session_uuid = asyncio.run(run_exchange())
        session = DetectionSession.objects.get(session_id=session_uuid)
        self.assertEqual(session.status, DetectionSession.Status.COMPLETED)
        self.assertGreaterEqual(session.total_frames, 1)
        self.assertGreaterEqual(session.records.count(), 1)
