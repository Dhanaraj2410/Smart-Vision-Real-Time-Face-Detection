from io import BytesIO, StringIO
from pathlib import Path
import tempfile
import threading
import uuid
from datetime import timedelta
from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import patch

import av
import cv2
import numpy as np
from PIL import Image
from django.core.management import call_command
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from django.urls import reverse
from django.utils import timezone

from smart_vision.detector import (
    FaceDetectorEngine,
    YuNetFaceDetector,
    assess_image_quality,
)
from smart_vision.tracker import FaceTracker
from smart_vision import config
from .processing import (
    VisionFrameProcessor,
    _scale_detections,
    _tile_starts,
    _offset_detections,
    _suppress_duplicate_detections,
    _apply_privacy_blur,
    draw_face_box,
    resolve_box_color,
)
from .models import (
    DetectionResult,
    DetectionSession,
    ImageProcessingRecord,
    SavedRecording,
    SavedScreenshot,
    VideoProcessingJob,
    VisitorIdentity,
)
from .streaming import StreamOptions
from .video_pipeline import (
    StreamingVideoWriter,
    _claim_video_job,
    _mark_job_failed,
    run_video_processing_job,
)


def _make_jpeg_bytes(width=320, height=240, color=(120, 160, 200), fmt="JPEG"):
    buf = BytesIO()
    Image.new("RGB", (width, height), color=color).save(buf, format=fmt)
    return buf.getvalue()


def _make_synthetic_mp4_bytes(width=160, height=120, frames=12, fps=12):
    with tempfile.TemporaryDirectory() as tmp_dir:
        out_path = Path(tmp_dir) / "sample.mp4"
        writer = StreamingVideoWriter(out_path, width, height, fps)
        for i in range(frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            cv2.rectangle(frame, (20 + i * 2, 20), (80 + i * 2, 80), (200, 180, 140), -1)
            writer.write(frame)
        writer.close()
        return out_path.read_bytes()


class DetectorEngineTests(TestCase):
    def test_scaled_box_maps_both_edges_before_rounding_dimensions(self):
        detections = [{"box": (13, 17, 17, 19)}]

        scaled = _scale_detections(detections, 1.5, 1.3)

        self.assertEqual(scaled[0]["box"], (20, 22, 25, 25))

    def test_balanced_profile_keeps_720p_input_at_native_resolution(self):
        class RecordingDetector:
            def __init__(self):
                self.frame_shapes = []
                self.options = None

            def analyze(
                self,
                frame,
                detect_eyes,
                detect_smiles,
                confidence_threshold,
                min_face_size,
            ):
                self.frame_shapes.append(frame.shape[:2])
                self.options = (
                    detect_eyes,
                    detect_smiles,
                    confidence_threshold,
                    min_face_size,
                )
                return []

        detector = RecordingDetector()
        processor = VisionFrameProcessor(detector, min_face_size=8)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        _, stats = processor.process_highres(
            frame,
            eyes_enabled=False,
            smiles_enabled=False,
            processing_mode="balanced",
        )

        self.assertEqual(detector.frame_shapes, [(720, 1280)])
        self.assertEqual(detector.options, (False, False, 0.45, (8, 8)))
        self.assertEqual(stats["face_count"], 0)

    def test_face_tracker_keeps_ids_when_detection_order_changes(self):
        tracker = FaceTracker()
        first = tracker.update([(10, 10, 30, 30), (100, 10, 30, 30)])

        reordered = tracker.update([(103, 11, 30, 30), (12, 11, 30, 30)])

        self.assertEqual(first, {0: 1, 1: 2})
        self.assertEqual(reordered, {0: 2, 1: 1})

    def test_yunet_clips_boxes_and_discards_fully_outside_faces(self):
        class FakeYuNet:
            def setInputSize(self, _size):
                pass

            def setScoreThreshold(self, _threshold):
                pass

            def detect(self, _frame):
                rows = np.array(
                    [
                        [-20, -20, 5, 5, *([0] * 10), 0.9],
                        [-5, -3, 30, 25, -1, -2, 20, 5, 10, 10, 3, 18, 19, 19, 0.9],
                    ],
                    dtype=np.float32,
                )
                return None, rows

        detector = YuNetFaceDetector.__new__(YuNetFaceDetector)
        detector._lock = threading.Lock()
        detector._detector = FakeYuNet()

        results = detector.analyze(
            np.zeros((32, 32, 3), dtype=np.uint8),
            detect_eyes=False,
            detect_smiles=False,
            min_face_size=16,
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["box"], (0, 0, 25, 22))
        self.assertEqual(
            results[0]["landmarks"],
            [(0, 0), (20, 5), (10, 10), (3, 18), (19, 19)],
        )

    def test_yunet_loads_and_gracefully_falls_back_when_weights_missing(self):
        engine = FaceDetectorEngine(preferred_model="yunet")
        self.assertEqual(engine.active_model, "yunet")
        self.assertTrue(engine.supports_confidence)

        fallback_engine = FaceDetectorEngine(
            preferred_model="yunet",
            yunet_model_path="smart_vision/weights/does_not_exist.onnx",
        )
        self.assertEqual(fallback_engine.active_model, "haar")
        self.assertIsNotNone(fallback_engine.fallback_reason)

    def test_image_quality_assessment_reports_metrics(self):
        dark_img = np.zeros((100, 100, 3), dtype=np.uint8)
        quality = assess_image_quality(dark_img)
        self.assertEqual(quality["quality_label"], "Challenging")
        self.assertTrue(any("Low lighting" in w for w in quality["warnings"]))


class ImageDetectionWorkflowTests(TestCase):
    def setUp(self):
        self.temp_media = tempfile.TemporaryDirectory()
        self.media_override = override_settings(MEDIA_ROOT=self.temp_media.name)
        self.media_override.enable()

    def tearDown(self):
        self.media_override.disable()
        self.temp_media.cleanup()

    def test_image_workspace_renders_and_landing_shows_three_modes(self):
        home = self.client.get(reverse("dashboard:landing"))
        self.assertEqual(home.status_code, 200)
        self.assertContains(home, "Live Camera Detection")
        self.assertContains(home, "Image Face Detection")
        self.assertContains(home, "Video Face Detection")
        self.assertContains(home, "Start Live Camera")
        self.assertContains(home, "Upload Image")
        self.assertContains(home, "Upload Video")

        image_page = self.client.get(reverse("detection:image"))
        self.assertEqual(image_page.status_code, 200)
        self.assertContains(image_page, "Detect Faces")
        self.assertContains(image_page, 'id="imgProcessingMode"')
        self.assertContains(image_page, 'id="imgSmallFaceMode"')

    def test_image_upload_rejects_invalid_extension_and_spoofed_content(self):
        bad_ext = SimpleUploadedFile("script.txt", b"hello", content_type="text/plain")
        resp1 = self.client.post(reverse("detection:detect_image_api"), {"image": bad_ext})
        self.assertEqual(resp1.status_code, 400)

        spoofed = SimpleUploadedFile("fake.jpg", b"not actually a jpeg", content_type="image/jpeg")
        resp2 = self.client.post(reverse("detection:detect_image_api"), {"image": spoofed})
        self.assertEqual(resp2.status_code, 400)

    def test_multi_face_image_detection_download_csv_gallery_and_isolation(self):
        fake_faces = np.array(
            [
                [30, 30, 80, 80, 50, 55, 85, 55, 68, 75, 55, 92, 82, 92, 0.94],
                [160, 40, 70, 70, 180, 60, 205, 60, 192, 78, 182, 94, 204, 94, 0.87],
            ],
            dtype=np.float32,
        )
        img_bytes = _make_jpeg_bytes(320, 240, fmt="PNG")
        upload = SimpleUploadedFile("group.png", img_bytes, content_type="image/png")

        with patch.object(
            YuNetFaceDetector,
            "analyze",
            return_value=[
                {
                    "box": (30, 30, 80, 80),
                    "confidence": 0.94,
                    "landmarks": [(50, 55), (85, 55), (68, 75), (55, 92), (82, 92)],
                    "eyes": [(12, 18, 16, 12), (44, 18, 16, 12)],
                    "smiles": [(20, 48, 36, 16)],
                    "model": "yunet",
                },
                {
                    "box": (160, 40, 70, 70),
                    "confidence": 0.87,
                    "landmarks": [(180, 60), (205, 60), (192, 78), (182, 94), (204, 94)],
                    "eyes": [],
                    "smiles": [],
                    "model": "yunet",
                },
            ],
        ):
            response = self.client.post(
                reverse("detection:detect_image_api"),
                {
                    "image": upload,
                    "model_name": "yunet",
                    "processing_mode": "high_accuracy",
                    "small_face_mode": "true",
                    "confidence_threshold": "0.60",
                    "min_face_size": "8",
                    "eyes_enabled": "on",
                    "smiles_enabled": "on",
                    "landmarks_enabled": "on",
                    "show_confidence": "on",
                    "include_crops": "on",
                },
            )

        self.assertEqual(response.status_code, 201, response.content)
        payload = response.json()
        self.assertEqual(payload["stats"]["face_count"], 2)
        self.assertEqual(payload["stats"]["processing_mode"], "high_accuracy")
        self.assertTrue(payload["stats"]["small_face_mode"])
        self.assertEqual(payload["stats"]["eye_count"], 2)
        self.assertEqual(payload["stats"]["smile_count"], 1)
        self.assertEqual(len(payload["detections"]), 2)
        self.assertEqual(len(payload["crops"]), 2)
        self.assertEqual(
            DetectionResult.objects.filter(image_record__record_id=payload["record_id"]).count(),
            2,
        )

        # Annotated result & download work for owning visitor
        res_view = self.client.get(payload["image_url"])
        self.assertEqual(res_view.status_code, 200)
        res_view.close()
        dl_view = self.client.get(payload["download_url"])
        self.assertEqual(dl_view.status_code, 200)
        self.assertIn("attachment;", dl_view["Content-Disposition"])
        dl_view.close()

        # CSV export works
        csv_view = self.client.get(payload["csv_url"])
        self.assertEqual(csv_view.status_code, 200)
        self.assertIn("0.9400", csv_view.content.decode("utf-8"))

        # Not in Gallery before explicit save
        self.assertEqual(SavedScreenshot.objects.count(), 0)

        # Other anonymous visitor cannot access, download, or save
        other_client = self.client_class()
        self.assertEqual(other_client.get(payload["image_url"]).status_code, 404)
        self.assertEqual(other_client.get(payload["download_url"]).status_code, 404)
        self.assertEqual(other_client.post(payload["save_url"]).status_code, 404)

        # Explicit save adds to Gallery
        save_resp = self.client.post(payload["save_url"])
        self.assertEqual(save_resp.status_code, 201)
        self.assertEqual(SavedScreenshot.objects.filter(source_mode="image").count(), 1)

        # Clear temp removes temporary file cleanly
        clear_resp = self.client.post(payload["clear_url"])
        self.assertEqual(clear_resp.status_code, 200)
        self.assertEqual(self.client.get(payload["image_url"]).status_code, 404)


class VideoDetectionWorkflowTests(TestCase):
    def setUp(self):
        self.temp_media = tempfile.TemporaryDirectory()
        self.media_override = override_settings(
            MEDIA_ROOT=self.temp_media.name,
            CELERY_TASK_ALWAYS_EAGER=True,
            VIDEO_TASK_BACKEND="local",
        )
        self.media_override.enable()

    def tearDown(self):
        self.media_override.disable()
        self.temp_media.cleanup()

    def test_video_workspace_and_upload_validation(self):
        page = self.client.get(reverse("detection:video"))
        self.assertEqual(page.status_code, 200)
        self.assertContains(page, "Start Video Detection")
        self.assertContains(page, 'id="vidProcessingMode"')
        self.assertContains(page, 'id="vidSmallFaceMode"')
        self.assertContains(page, 'id="vidConfidence" type="range" min="0.20" max="0.90"')
        self.assertContains(page, 'id="vidMinFace" type="range" min="8"')
        self.assertContains(page, "Original Video")
        self.assertContains(page, "Processed Video (Face Detection)")
        self.assertContains(page, 'id="vidCurrentFaces"')

        bad_video = SimpleUploadedFile("bad.mp4", b"not a valid mp4", content_type="video/mp4")
        resp = self.client.post(reverse("detection:create_video_job"), {"video": bad_video})
        self.assertEqual(resp.status_code, 400)

    def test_video_dispatch_failure_cleans_upload_and_marks_session_failed(self):
        upload = SimpleUploadedFile(
            "dispatch-failure.mp4",
            _make_synthetic_mp4_bytes(frames=4, fps=4),
            content_type="video/mp4",
        )

        with patch(
            "detection.views.dispatch_video_job",
            side_effect=RuntimeError("worker unavailable"),
        ):
            response = self.client.post(
                reverse("detection:create_video_job"),
                {"video": upload},
            )

        self.assertEqual(response.status_code, 503)
        job = VideoProcessingJob.objects.get(
            original_filename="dispatch-failure.mp4"
        )
        self.assertEqual(job.status, VideoProcessingJob.Status.FAILED)
        self.assertEqual(job.input_path, "")
        self.assertFalse(
            (Path(self.temp_media.name) / "temp_uploads"
             / str(job.visitor_id) / f"{job.job_id}.mp4").exists()
        )
        job.session.refresh_from_db()
        self.assertEqual(job.session.status, DetectionSession.Status.FAILED)

    def test_video_settings_reach_detector(self):
        upload = SimpleUploadedFile(
            "custom-settings.mp4",
            _make_synthetic_mp4_bytes(width=160, height=120, frames=4, fps=4),
            content_type="video/mp4",
        )

        with patch.object(YuNetFaceDetector, "analyze", return_value=[]) as analyze_mock:
            response = self.client.post(
                reverse("detection:create_video_job"),
                {
                    "video": upload,
                    "model_name": "yunet",
                    "confidence_threshold": "0.75",
                    "min_face_size": "8",
                    "small_face_mode": "false",
                },
            )

        self.assertEqual(response.status_code, 201, response.content)
        analyze_mock.assert_called()
        self.assertEqual(
            analyze_mock.call_args.kwargs["confidence_threshold"], 0.75
        )
        self.assertEqual(analyze_mock.call_args.kwargs["min_face_size"], (8, 8))

    def test_video_processing_end_to_end_download_csv_save_and_isolation(self):
        mp4_bytes = _make_synthetic_mp4_bytes(width=160, height=120, frames=8, fps=8)
        upload = SimpleUploadedFile("clip.mp4", mp4_bytes, content_type="video/mp4")

        with patch.object(
            YuNetFaceDetector,
            "analyze",
            return_value=[
                {
                    "box": (25, 25, 50, 50),
                    "confidence": 0.91,
                    "landmarks": [(35, 40), (55, 40), (45, 50), (38, 60), (52, 60)],
                    "eyes": [],
                    "smiles": [],
                    "model": "yunet",
                },
                {
                    "box": (100, 25, 45, 50),
                    "confidence": 0.88,
                    "landmarks": [],
                    "eyes": [],
                    "smiles": [],
                    "model": "yunet",
                },
            ],
        ) as analyze_mock:
            create_resp = self.client.post(
                reverse("detection:create_video_job"),
                {
                    "video": upload,
                    "model_name": "yunet",
                    "processing_mode": "fast",
                    "small_face_mode": "false",
                    "frame_skip": "2",
                    "privacy_enabled": "on",
                },
            )
            analyze_mock.assert_called()
            self.assertEqual(
                analyze_mock.call_args.kwargs["confidence_threshold"], 0.45
            )
            self.assertEqual(
                analyze_mock.call_args.kwargs["min_face_size"], (8, 8)
            )

        self.assertEqual(create_resp.status_code, 201, create_resp.content)
        job_id = create_resp.json()["job_id"]

        status_resp = self.client.get(reverse("detection:video_job_status", args=(job_id,)))
        self.assertEqual(status_resp.status_code, 200)
        status_data = status_resp.json()
        self.assertEqual(status_data["status"], "completed")
        self.assertEqual(status_data["model_used"], "yunet")
        self.assertEqual(status_data["processing_mode"], "fast")
        self.assertFalse(status_data["small_face_mode"])
        self.assertEqual(status_data["progress_percent"], 100.0)
        self.assertGreaterEqual(status_data["total_frames"], 8)
        self.assertEqual(status_data["current_face_count"], 2)
        self.assertEqual(status_data["max_faces"], 2)
        self.assertEqual(status_data["total_face_detections"], 8)

        job = VideoProcessingJob.objects.get(job_id=job_id)
        self.assertEqual(job.settings_json["processing_mode"], "fast")
        self.assertFalse(job.settings_json["small_face_mode"])
        self.assertEqual(job.confidence_threshold, 0.45)
        self.assertEqual(job.min_face_size, 8)
        # Input upload must be cleaned up automatically
        self.assertEqual(job.input_path, "")
        output_path = Path(self.temp_media.name) / job.output_path
        self.assertTrue(output_path.is_file())
        with av.open(str(output_path), mode="r") as processed_video:
            output_stream = processed_video.streams.video[0]
            output_frames = [
                frame.to_ndarray(format="bgr24")
                for frame in processed_video.decode(output_stream)
            ]
        self.assertEqual(len(output_frames), 8)
        # Verify the annotated outline survives encoding, even with privacy blur on.
        for annotated_frame in output_frames[:2]:
            border_pixel = annotated_frame[25, 25].astype(np.int16)
            face_interior_pixel = annotated_frame[35, 35].astype(np.int16)
            self.assertGreater(
                np.linalg.norm(border_pixel - face_interior_pixel),
                35,
                f"Encoded outline pixel {border_pixel.tolist()} did not differ "
                f"from blurred face interior {face_interior_pixel.tolist()}",
            )
            self.assertGreater(border_pixel[0], border_pixel[2])
            border_strip = annotated_frame[35:46, 25]
            visible_box_pixels = np.count_nonzero(
                (border_strip[:, 0] > 100)
                & (border_strip[:, 0] > border_strip[:, 2] + 40)
            )
            self.assertGreaterEqual(visible_box_pixels, 4)

        # Download & preview work for owner, 404 for another visitor
        preview_resp = self.client.get(status_data["preview_url"])
        self.assertEqual(preview_resp.status_code, 200)
        preview_resp.close()
        download_resp = self.client.get(status_data["download_url"])
        self.assertEqual(download_resp.status_code, 200)
        self.assertIn("attachment;", download_resp["Content-Disposition"])
        download_resp.close()

        other_client = self.client_class()
        self.assertEqual(
            other_client.get(create_resp.json()["status_url"]).status_code, 404
        )
        self.assertEqual(other_client.get(status_data["download_url"]).status_code, 404)

        # CSV export
        csv_resp = self.client.get(status_data["csv_url"])
        self.assertEqual(csv_resp.status_code, 200)
        self.assertIn("clip.mp4", csv_resp.content.decode("utf-8"))

        # Not saved to Gallery unless requested
        self.assertEqual(SavedRecording.objects.count(), 0)
        save_resp = self.client.post(status_data["save_url"])
        self.assertEqual(save_resp.status_code, 201)
        self.assertEqual(SavedRecording.objects.filter(source_mode="video").count(), 1)

        # Clear temporary job video
        clear_resp = self.client.post(reverse("detection:clear_video_job", args=(job_id,)))
        self.assertEqual(clear_resp.status_code, 200)
        job.refresh_from_db()
        self.assertEqual(job.output_path, "")

    @patch("detection.video_pipeline.av.open")
    def test_video_worker_fails_when_decoder_returns_no_frames(self, open_container):
        visitor = VisitorIdentity.objects.create(visitor_id=uuid.uuid4())
        session = DetectionSession.objects.create(visitor=visitor, mode="video")
        input_path = Path(self.temp_media.name) / "temp_uploads" / "empty.mp4"
        input_path.parent.mkdir(parents=True, exist_ok=True)
        input_path.write_bytes(b"test decoder input")
        job = VideoProcessingJob.objects.create(
            visitor=visitor,
            session=session,
            original_filename="empty.mp4",
            video_format="mp4",
            input_path="temp_uploads/empty.mp4",
            width=160,
            height=120,
            source_fps=10,
            total_frames=5,
            status=VideoProcessingJob.Status.QUEUED,
        )
        stream = SimpleNamespace(
            width=160,
            height=120,
            average_rate=Fraction(10, 1),
            base_rate=None,
            frames=5,
            codec_context=SimpleNamespace(name="test"),
        )
        container = open_container.return_value
        container.streams.video = [stream]
        container.decode.return_value = iter(())

        run_video_processing_job(str(job.job_id))

        job.refresh_from_db()
        self.assertEqual(job.status, VideoProcessingJob.Status.FAILED)
        self.assertIn("no readable frames", job.error_message)
        self.assertFalse(job.output_path)

    def test_video_job_pause_resume_and_cancel_controls(self):
        visitor = VisitorIdentity.objects.create(visitor_id=uuid.uuid4())
        session = DetectionSession.objects.create(visitor=visitor, mode="video")
        job = VideoProcessingJob.objects.create(
            visitor=visitor,
            session=session,
            original_filename="queued.mp4",
            video_format="mp4",
            status=VideoProcessingJob.Status.PROCESSING,
        )
        # Set signed visitor cookie on client
        from .tests import set_visitor_cookie

        set_visitor_cookie(self.client, visitor.visitor_id)

        pause_resp = self.client.post(reverse("detection:pause_video_job", args=(job.job_id,)))
        self.assertEqual(pause_resp.status_code, 200)
        self.assertEqual(pause_resp.json()["status"], "paused")

        resume_resp = self.client.post(reverse("detection:resume_video_job", args=(job.job_id,)))
        self.assertEqual(resume_resp.status_code, 200)
        self.assertEqual(resume_resp.json()["status"], "processing")

        cancel_resp = self.client.post(reverse("detection:cancel_video_job", args=(job.job_id,)))
        self.assertEqual(cancel_resp.status_code, 200)
        self.assertEqual(cancel_resp.json()["status"], "cancelled")

    def test_video_result_supports_http_range_and_rejects_invalid_range(self):
        visitor = VisitorIdentity.objects.create(visitor_id=uuid.uuid4())
        session = DetectionSession.objects.create(
            visitor=visitor, mode="video", status=DetectionSession.Status.COMPLETED
        )
        output_rel = "temp_videos/range-test.mp4"
        output_abs = Path(self.temp_media.name) / output_rel
        output_abs.parent.mkdir(parents=True, exist_ok=True)
        payload = b"0123456789abcdef" * 4
        output_abs.write_bytes(payload)
        job = VideoProcessingJob.objects.create(
            visitor=visitor,
            session=session,
            original_filename="range.mp4",
            video_format="mp4",
            output_path=output_rel,
            status=VideoProcessingJob.Status.COMPLETED,
        )
        from .tests import set_visitor_cookie

        set_visitor_cookie(self.client, visitor.visitor_id)

        partial = self.client.get(
            reverse("detection:video_job_result", args=(job.job_id,)),
            HTTP_RANGE="bytes=0-15",
        )
        self.assertEqual(partial.status_code, 206)
        self.assertEqual(partial["Content-Range"], f"bytes 0-15/{len(payload)}")
        self.assertEqual(partial["Accept-Ranges"], "bytes")
        self.assertEqual(b"".join(partial.streaming_content), payload[:16])
        partial.close()

        invalid = self.client.get(
            reverse("detection:video_job_result", args=(job.job_id,)),
            HTTP_RANGE="bytes=9999-10010",
        )
        self.assertEqual(invalid.status_code, 416)
        invalid.close()

    def test_save_video_and_image_to_gallery_are_idempotent(self):
        visitor = VisitorIdentity.objects.create(visitor_id=uuid.uuid4())
        from .tests import set_visitor_cookie

        set_visitor_cookie(self.client, visitor.visitor_id)

        img_session = DetectionSession.objects.create(
            visitor=visitor, mode="image", status=DetectionSession.Status.COMPLETED
        )
        img_rel = "temp_images/idem.jpg"
        img_abs = Path(self.temp_media.name) / img_rel
        img_abs.parent.mkdir(parents=True, exist_ok=True)
        img_abs.write_bytes(_make_jpeg_bytes())
        rec = ImageProcessingRecord.objects.create(
            visitor=visitor,
            session=img_session,
            original_filename="idem.jpg",
            image_format="JPEG",
            temp_annotated_path=img_rel,
        )
        first_img_save = self.client.post(
            reverse("detection:save_image_to_gallery", args=(rec.record_id,))
        )
        second_img_save = self.client.post(
            reverse("detection:save_image_to_gallery", args=(rec.record_id,))
        )
        self.assertEqual(first_img_save.status_code, 201)
        self.assertEqual(second_img_save.status_code, 200)
        self.assertTrue(second_img_save.json()["already_saved"])
        self.assertEqual(SavedScreenshot.objects.filter(session=img_session).count(), 1)

        vid_session = DetectionSession.objects.create(
            visitor=visitor, mode="video", status=DetectionSession.Status.COMPLETED
        )
        vid_rel = "temp_videos/idem.mp4"
        vid_abs = Path(self.temp_media.name) / vid_rel
        vid_abs.parent.mkdir(parents=True, exist_ok=True)
        vid_abs.write_bytes(_make_synthetic_mp4_bytes(frames=4, fps=4))
        job = VideoProcessingJob.objects.create(
            visitor=visitor,
            session=vid_session,
            original_filename="idem.mp4",
            video_format="mp4",
            output_path=vid_rel,
            duration_seconds=1.0,
            status=VideoProcessingJob.Status.COMPLETED,
        )
        first_vid_save = self.client.post(
            reverse("detection:save_video_job_to_gallery", args=(job.job_id,))
        )
        second_vid_save = self.client.post(
            reverse("detection:save_video_job_to_gallery", args=(job.job_id,))
        )
        self.assertEqual(first_vid_save.status_code, 201)
        self.assertEqual(second_vid_save.status_code, 200)
        self.assertTrue(second_vid_save.json()["already_saved"])
        self.assertEqual(SavedRecording.objects.filter(session=vid_session).count(), 1)

    def test_create_video_job_enforces_per_visitor_concurrent_limit(self):
        visitor = VisitorIdentity.objects.create(visitor_id=uuid.uuid4())
        from .tests import set_visitor_cookie

        set_visitor_cookie(self.client, visitor.visitor_id)
        for idx in range(2):
            session = DetectionSession.objects.create(visitor=visitor, mode="video")
            VideoProcessingJob.objects.create(
                visitor=visitor,
                session=session,
                original_filename=f"active-{idx}.mp4",
                video_format="mp4",
                status=VideoProcessingJob.Status.PROCESSING,
            )

        mp4_bytes = _make_synthetic_mp4_bytes(frames=4, fps=4)
        upload = SimpleUploadedFile("extra.mp4", mp4_bytes, content_type="video/mp4")
        resp = self.client.post(reverse("detection:create_video_job"), {"video": upload})
        self.assertEqual(resp.status_code, 429)

    def test_worker_claim_preserves_pause_and_cancel_state(self):
        visitor = VisitorIdentity.objects.create(visitor_id=uuid.uuid4())
        session = DetectionSession.objects.create(visitor=visitor, mode="video")
        paused_job = VideoProcessingJob.objects.create(
            visitor=visitor,
            session=session,
            original_filename="paused.mp4",
            video_format="mp4",
            status=VideoProcessingJob.Status.PAUSED,
        )

        self.assertTrue(_claim_video_job(paused_job))
        paused_job.refresh_from_db()
        self.assertEqual(paused_job.status, VideoProcessingJob.Status.PAUSED)
        self.assertIsNone(paused_job.started_at)

        input_path = Path(self.temp_media.name) / "temp_uploads" / "cancelled.mp4"
        input_path.parent.mkdir(parents=True, exist_ok=True)
        input_path.write_bytes(b"cancelled input")
        cancelled_job = VideoProcessingJob.objects.create(
            visitor=visitor,
            session=session,
            original_filename="cancelled.mp4",
            video_format="mp4",
            input_path="temp_uploads/cancelled.mp4",
            status=VideoProcessingJob.Status.CANCELLED,
        )

        self.assertFalse(_claim_video_job(cancelled_job))
        cancelled_job.refresh_from_db()
        self.assertEqual(cancelled_job.status, VideoProcessingJob.Status.CANCELLED)
        self.assertEqual(cancelled_job.input_path, "")
        self.assertFalse(input_path.exists())

    def test_failure_does_not_overwrite_cancelled_video_job(self):
        visitor = VisitorIdentity.objects.create(visitor_id=uuid.uuid4())
        session = DetectionSession.objects.create(visitor=visitor, mode="video")
        job = VideoProcessingJob.objects.create(
            visitor=visitor,
            session=session,
            original_filename="cancelled.mp4",
            video_format="mp4",
            status=VideoProcessingJob.Status.CANCELLED,
        )

        _mark_job_failed(job, "late worker error")

        job.refresh_from_db()
        session.refresh_from_db()
        self.assertEqual(job.status, VideoProcessingJob.Status.CANCELLED)
        self.assertEqual(session.status, DetectionSession.Status.ACTIVE)

    def test_cleanup_expired_media_removes_expired_temp_files(self):
        visitor = VisitorIdentity.objects.create(visitor_id=uuid.uuid4())
        session = DetectionSession.objects.create(
            visitor=visitor, mode="image", status=DetectionSession.Status.COMPLETED
        )
        temp_img = Path(self.temp_media.name) / "temp_images" / "old.jpg"
        temp_img.parent.mkdir(parents=True, exist_ok=True)
        temp_img.write_bytes(_make_jpeg_bytes())

        rec = ImageProcessingRecord.objects.create(
            visitor=visitor,
            session=session,
            original_filename="old.jpg",
            image_format="JPEG",
            temp_annotated_path="temp_images/old.jpg",
        )
        ImageProcessingRecord.objects.filter(pk=rec.pk).update(
            created_at=timezone.now() - timedelta(hours=48)
        )

        out = StringIO()
        call_command("cleanup_expired_media", include_temp=True, execute=True, stdout=out)
        self.assertFalse(temp_img.exists())
        self.assertIn("1 temp image(s)", out.getvalue())

    def test_close_stale_sessions_also_marks_stale_video_jobs_failed_and_cleans_input(self):
        visitor = VisitorIdentity.objects.create(visitor_id=uuid.uuid4())
        session = DetectionSession.objects.create(
            visitor=visitor,
            mode=DetectionSession.Mode.VIDEO,
            status=DetectionSession.Status.ACTIVE,
        )
        orphan_input = Path(self.temp_media.name) / "temp_uploads" / "stale.mp4"
        orphan_input.parent.mkdir(parents=True, exist_ok=True)
        orphan_input.write_bytes(b"ftypmp42")
        job = VideoProcessingJob.objects.create(
            visitor=visitor,
            session=session,
            original_filename="stale.mp4",
            video_format="mp4",
            input_path="temp_uploads/stale.mp4",
            status=VideoProcessingJob.Status.PROCESSING,
        )
        old_ts = timezone.now() - timedelta(minutes=120)
        DetectionSession.objects.filter(pk=session.pk).update(started_at=old_ts)
        VideoProcessingJob.objects.filter(pk=job.pk).update(created_at=old_ts)

        out = StringIO()
        call_command("close_stale_sessions", older_than_minutes=60, stdout=out)

        session.refresh_from_db()
        job.refresh_from_db()
        self.assertEqual(session.status, DetectionSession.Status.FAILED)
        self.assertEqual(job.status, VideoProcessingJob.Status.FAILED)
        self.assertEqual(job.input_path, "")
        self.assertFalse(orphan_input.exists())
        self.assertIn("1 stale session(s) and 1 stale video job(s)", out.getvalue())


class LiveStreamOptionsAndDashboardTests(TestCase):
    def test_live_camera_defaults_allow_small_low_confidence_faces(self):
        options = StreamOptions()

        self.assertEqual(options.confidence_threshold, 0.45)
        self.assertEqual(options.min_face_size, 8)

        options.update(
            {
                "type": "settings",
                "min_face_size": 8,
            }
        )
        self.assertEqual(options.min_face_size, 8)

    def test_live_workspace_exposes_camera_device_selection(self):
        response = self.client.get("/detect/live/")

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'id="cameraDevice"')
        self.assertContains(response, "Default camera")

    def test_stream_options_validates_extended_detector_controls(self):
        options = StreamOptions()
        accepted = options.update(
            {
                "type": "settings",
                "model_name": "haar",
                "confidence_threshold": 0.75,
                "min_face_size": 60,
                "blur_mode": "gaussian",
                "box_color": "indigo",
                "landmarks_enabled": True,
                "show_confidence": False,
            }
        )
        self.assertTrue(accepted)
        self.assertEqual(options.model_name, "haar")
        self.assertEqual(options.confidence_threshold, 0.75)
        self.assertEqual(options.min_face_size, 60)
        self.assertEqual(options.blur_mode, "gaussian")
        self.assertTrue(options.landmarks_enabled)
        self.assertFalse(options.show_confidence)

    def test_dashboard_tracks_image_and_video_counts(self):
        resp = self.client.get(reverse("dashboard:home"))
        self.assertEqual(resp.status_code, 200)
        self.assertIn("image_count", resp.context)
        self.assertIn("video_count", resp.context)
        self.assertIn("mode_chart_data", resp.context)


class ProcessingHelpersTests(TestCase):
    def test_draw_face_box_draws_black_outline_and_color_fill(self):
        frame = np.zeros((40, 60, 3), dtype=np.uint8)
        draw_face_box(frame, 10, 10, 20, 30, (255, 0, 0))

        self.assertTrue(np.array_equal(frame[11, 15], [255, 0, 0]))
        self.assertTrue(np.array_equal(frame[15, 14], [0, 0, 0]))

    def test_suppress_duplicate_detections_removes_overlapping_boxes(self):
        results = [
            {"box": (10, 10, 20, 20), "confidence": 0.9},
            {"box": (14, 14, 20, 20), "confidence": 0.8},
            {"box": (100, 100, 20, 20), "confidence": 0.7},
        ]
        kept = _suppress_duplicate_detections(results)

        self.assertEqual(len(kept), 2)
        self.assertEqual(kept[0]["box"], (10, 10, 20, 20))
        self.assertEqual(kept[1]["box"], (100, 100, 20, 20))

    def test_scale_detections_identity_and_rounding(self):
        results = [{"box": (13, 17, 17, 19)}]

        self.assertEqual(_scale_detections(results, 1.0, 1.0), results)
        scaled = _scale_detections(results, 1.5, 1.3)
        self.assertEqual(scaled[0]["box"], (20, 22, 25, 25))
        self.assertEqual(scaled[0].get("landmarks"), [])

    def test_apply_privacy_blur_returns_empty_region_unchanged(self):
        region = np.zeros((0, 0), dtype=np.uint8)
        self.assertTrue(np.array_equal(_apply_privacy_blur(region, 0, 0), region))

    def test_tile_starts_returns_single_start_when_frame_smaller_than_tile(self):
        self.assertEqual(_tile_starts(400, 1280, 0.20), [0])

    def test_tile_starts_covers_full_length_with_final_tile(self):
        self.assertEqual(_tile_starts(2000, 1280, 0.20), [0, 720])

    def test_offset_detections_shifts_boxes_by_tile_origin(self):
        results = [{"box": (10, 10, 20, 20)}]
        offset = _offset_detections(results, 100, 200)

        self.assertEqual(offset[0]["box"], (110, 210, 20, 20))

    def test_resolve_box_color_returns_preset_and_hex(self):
        self.assertEqual(resolve_box_color("sky"), config.BOX_COLOR_PRESETS["sky"][1])
        self.assertEqual(resolve_box_color("#ff0000"), (0, 0, 255))

    def test_processor_configure_clamps_min_face_size(self):
        processor = VisionFrameProcessor(min_face_size=100)
        processor.configure(min_face_size=4)
        self.assertEqual(processor.min_face_size, 8)
        processor.configure(min_face_size=1000)
        self.assertEqual(processor.min_face_size, 400)

    def test_stream_options_propagates_draw_privacy_boxes_to_processor(self):
        class SingleFaceDetector:
            def analyze(self, frame, detect_eyes=True, detect_smiles=True):
                return [{"box": (40, 40, 60, 60), "eyes": [], "smiles": []}]

        processor = VisionFrameProcessor(detector=SingleFaceDetector())
        options = StreamOptions()
        accepted = options.update(
            {
                "type": "settings",
                "draw_privacy_boxes": True,
                "privacy_enabled": True,
                "box_color": "#00ff00",
            },
            processor=processor,
        )
        self.assertTrue(accepted)
        self.assertTrue(processor.draw_privacy_boxes)
        frame = np.zeros((140, 140, 3), dtype=np.uint8)
        rendered, _ = processor.process(frame, True, False, False, True)
        # Green inner box border should be drawn on the bottom blurred face boundary
        self.assertGreater(int(rendered[97:100, 70, 1].max()), 200)


class HistoryAndGalleryFilterTests(TestCase):
    def setUp(self):
        self.temp_media = tempfile.TemporaryDirectory()
        self.media_override = override_settings(MEDIA_ROOT=self.temp_media.name)
        self.media_override.enable()
        self.visitor = VisitorIdentity.objects.create(visitor_id=uuid.uuid4())
        self.other_visitor = VisitorIdentity.objects.create(visitor_id=uuid.uuid4())
        from .tests import set_visitor_cookie

        set_visitor_cookie(self.client, self.visitor.visitor_id)

        self.live_session = DetectionSession.objects.create(
            visitor=self.visitor,
            mode=DetectionSession.Mode.LIVE,
            model_name="yunet",
            status=DetectionSession.Status.COMPLETED,
        )
        self.image_session = DetectionSession.objects.create(
            visitor=self.visitor,
            mode=DetectionSession.Mode.IMAGE,
            model_name="haar",
            status=DetectionSession.Status.COMPLETED,
        )
        self.other_session = DetectionSession.objects.create(
            visitor=self.other_visitor,
            mode=DetectionSession.Mode.IMAGE,
            model_name="haar",
            status=DetectionSession.Status.COMPLETED,
        )

    def tearDown(self):
        self.media_override.disable()
        self.temp_media.cleanup()

    def test_history_filters_by_mode_and_search_query_with_isolation(self):
        resp = self.client.get(
            reverse("detection:history"),
            {"mode": "image", "q": "haar"},
        )
        self.assertEqual(resp.status_code, 200)
        ids = list(resp.context["sessions"].values_list("pk", flat=True))
        self.assertEqual(ids, [self.image_session.pk])

        csv_resp = self.client.get(
            reverse("detection:export_history_csv"),
            {"mode": "image"},
        )
        self.assertEqual(csv_resp.status_code, 200)
        body = csv_resp.content.decode("utf-8")
        self.assertIn("Mode,Model", body)
        self.assertIn(str(self.image_session.session_id), body)
        self.assertNotIn(str(self.other_session.session_id), body)

    def test_gallery_filters_by_source_mode_and_search_query(self):
        shot_live = SavedScreenshot.objects.create(
            visitor=self.visitor,
            session=self.live_session,
            source_mode=SavedScreenshot.SourceMode.LIVE,
            title="Webcam capture",
            image=SimpleUploadedFile("live.jpg", _make_jpeg_bytes()),
        )
        shot_image = SavedScreenshot.objects.create(
            visitor=self.visitor,
            session=self.image_session,
            source_mode=SavedScreenshot.SourceMode.IMAGE,
            title="Portrait photo",
            image=SimpleUploadedFile("portrait.jpg", _make_jpeg_bytes()),
        )
        SavedScreenshot.objects.create(
            visitor=self.other_visitor,
            session=self.other_session,
            source_mode=SavedScreenshot.SourceMode.IMAGE,
            title="Portrait secret",
            image=SimpleUploadedFile("secret.jpg", _make_jpeg_bytes()),
        )

        resp = self.client.get(
            reverse("detection:gallery"),
            {"source_mode": "image", "q": "Portrait"},
        )
        self.assertEqual(resp.status_code, 200)
        pks = [s.pk for s in resp.context["screenshots"]]
        self.assertEqual(pks, [shot_image.pk])
        self.assertNotIn(shot_live.pk, pks)
        shot_live.image.close()
        shot_image.image.close()
