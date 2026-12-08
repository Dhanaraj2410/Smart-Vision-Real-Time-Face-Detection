import unittest
from datetime import datetime
from pathlib import Path
import tempfile

import numpy as np

from smart_vision.app import (
    camera_recording_fps,
    parse_args,
    timestamped_output_path,
    update_fps,
)
from smart_vision.detector import (
    FaceDetectorEngine,
    assess_image_quality,
    extract_face_crops,
)
from smart_vision.tracker import FaceTracker
from detection.processing import VisionFrameProcessor


class EngineAndTrackerTests(unittest.TestCase):
    def test_fps_estimate_uses_time_since_resume_not_pause_duration(self):
        resumed_at = 100.0
        next_frame_at = 100.05

        estimate = update_fps(30.0, resumed_at, next_frame_at)

        self.assertAlmostEqual(estimate, 28.5)

    def test_desktop_cli_accepts_camera_index_and_rejects_negative_values(self):
        self.assertEqual(parse_args(["--camera-index", "2"]).camera_index, 2)
        with self.assertRaises(SystemExit):
            parse_args(["--camera-index", "-1"])

    def test_recording_uses_a_valid_camera_fps_or_fallback(self):
        class FakeCamera:
            def __init__(self, fps):
                self.fps = fps

            def get(self, _property):
                return self.fps

        self.assertEqual(camera_recording_fps(FakeCamera(29.97)), 29.97)
        self.assertEqual(camera_recording_fps(FakeCamera(0)), 20.0)
        self.assertEqual(camera_recording_fps(FakeCamera(float("nan"))), 20.0)
        self.assertEqual(camera_recording_fps(FakeCamera(240)), 20.0)

    def test_output_paths_do_not_collide_within_the_same_second(self):
        first = datetime(2026, 12, 3, 23, 45, 10, 123456)
        second = datetime(2026, 12, 3, 23, 45, 10, 654321)
        with tempfile.TemporaryDirectory() as output_dir:
            paths = {
                timestamped_output_path(
                    Path(output_dir), "screenshot", ".jpg", first
                ),
                timestamped_output_path(
                    Path(output_dir), "screenshot", ".jpg", second
                ),
            }

        self.assertEqual(len(paths), 2)

    def test_face_tracker_preserves_ids_across_brief_occlusion(self):
        tracker = FaceTracker(max_distance=80, max_disappeared=2)
        first = tracker.update([(20, 20, 60, 60)])
        self.assertEqual(first[0], 1)

        # Face missing for 1 frame
        self.assertEqual(tracker.update([]), {})
        # Reappears nearby -> keeps ID 1
        reappeared = tracker.update([(24, 22, 60, 60)])
        self.assertEqual(reappeared[0], 1)

    def test_processor_highres_handles_gaussian_blur_and_color_presets(self):
        engine = FaceDetectorEngine(preferred_model="haar")
        processor = VisionFrameProcessor(
            detector=engine,
            box_color="indigo",
            blur_mode="gaussian",
        )
        frame = np.full((180, 240, 3), 128, dtype=np.uint8)
        rendered, stats = processor.process_highres(frame, privacy_enabled=True)
        self.assertEqual(rendered.shape, frame.shape)
        self.assertEqual(stats["model_used"], "haar")
        self.assertGreaterEqual(stats["processing_time_ms"], 0.0)

    def test_high_resolution_tiles_preserve_coordinates_and_suppress_duplicates(self):
        class FakeTiledDetector:
            active_model = "fake"
            model_key = "fake"
            supports_confidence = True

            def __init__(self):
                self.calls = 0

            def analyze(
                self,
                frame,
                detect_eyes=True,
                detect_smiles=True,
                confidence_threshold=0.45,
                min_face_size=(16, 16),
            ):
                self.calls += 1
                if self.calls == 2:
                    return [{
                        "box": (600, 100, 60, 60),
                        "confidence": 0.80,
                        "landmarks": [(605, 110)],
                        "eyes": [],
                        "smiles": [],
                    }]
                if self.calls == 3:
                    return [{
                        "box": (24, 100, 60, 60),
                        "confidence": 0.92,
                        "landmarks": [(29, 110)],
                        "eyes": [],
                        "smiles": [],
                    }]
                return []

        processor = VisionFrameProcessor(
            detector=FakeTiledDetector(),
            min_face_size=16,
        )
        frame = np.zeros((500, 1500, 3), dtype=np.uint8)

        _, stats = processor.process_highres(
            frame,
            eyes_enabled=False,
            smiles_enabled=False,
            processing_mode="high_accuracy",
            small_face_mode=True,
        )

        self.assertEqual(stats["tile_count"], 3)
        self.assertEqual(stats["face_count"], 1)
        self.assertEqual(stats["detections"][0]["box"], [600, 100, 60, 60])
        self.assertEqual(stats["detections"][0]["confidence"], 0.92)
        self.assertEqual(stats["detections"][0]["landmarks"], [(605, 110)])

    def test_balanced_1080p_small_face_scan_limits_redundant_tile_inferences(self):
        class CountingDetector:
            active_model = "fake"
            model_key = "fake"
            supports_confidence = True

            def __init__(self):
                self.frame_shapes = []

            def analyze(
                self,
                frame,
                detect_eyes=True,
                detect_smiles=True,
                confidence_threshold=0.45,
                min_face_size=(16, 16),
            ):
                self.frame_shapes.append(frame.shape[:2])
                return []

        detector = CountingDetector()
        processor = VisionFrameProcessor(detector=detector, min_face_size=24)
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

        _, stats = processor.process_highres(
            frame,
            eyes_enabled=False,
            smiles_enabled=False,
            processing_mode="balanced",
            small_face_mode=True,
        )

        self.assertEqual(stats["tile_count"], 2)
        self.assertEqual(
            detector.frame_shapes,
            [(720, 1280), (1080, 1280), (1080, 1280)],
        )

    def test_quality_check_returns_expected_keys(self):
        frame = np.random.default_rng(42).integers(0, 255, (120, 160, 3), dtype=np.uint8)
        quality = assess_image_quality(frame)
        self.assertIn("sharpness", quality)
        self.assertIn("brightness", quality)
        self.assertIn("quality_label", quality)

    def test_quality_check_accepts_grayscale_and_rejects_unsupported_shapes(self):
        grayscale_quality = assess_image_quality(np.zeros((40, 50), dtype=np.uint8))

        self.assertEqual(grayscale_quality["brightness"], 0.0)
        with self.assertRaisesRegex(ValueError, "grayscale or BGR"):
            assess_image_quality(np.zeros((40, 50, 4), dtype=np.uint8))

    def test_face_crops_skip_outside_boxes_and_clip_partial_boxes(self):
        frame = np.zeros((20, 30, 3), dtype=np.uint8)
        crops = extract_face_crops(
            frame,
            [
                {"box": (-20, 4, 5, 5)},
                {"box": (-2, 3, 8, 7)},
                {"box": (2, 2, -1, 4)},
            ],
            padding_ratio=0,
        )

        self.assertEqual([item["index"] for item in crops], [1])
        self.assertEqual(crops[0]["image"].shape, (7, 6, 3))
        self.assertFalse(crops[0]["aligned"])

    def test_extract_face_crops_aligns_tilted_face_using_eye_landmarks(self):
        frame = np.full((120, 120, 3), 64, dtype=np.uint8)
        crops = extract_face_crops(
            frame,
            [
                {
                    "box": (30, 30, 50, 50),
                    "landmarks": [(42, 48), (68, 56), (55, 62), (45, 72), (65, 72)],
                },
                {
                    "box": (10, 10, 20, 20),
                    "landmarks": [],
                },
            ],
            padding_ratio=0.1,
            align=True,
        )

        self.assertEqual(len(crops), 2)
        self.assertTrue(crops[0]["aligned"])
        self.assertFalse(crops[1]["aligned"])
        self.assertGreater(crops[0]["image"].shape[0], 0)
        self.assertGreater(crops[0]["image"].shape[1], 0)


if __name__ == "__main__":
    unittest.main()
