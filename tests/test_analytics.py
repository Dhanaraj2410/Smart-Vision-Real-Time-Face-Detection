import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from smart_vision import config
from smart_vision.analytics import SessionAnalytics


class SessionAnalyticsTests(unittest.TestCase):
    def test_feature_metrics_count_frames_not_faces(self):
        analytics = SessionAnalytics()
        analytics.update([
            {"eyes": [(1, 2, 3, 4)], "smiles": []},
            {"eyes": [(5, 6, 7, 8)], "smiles": [(1, 2, 3, 4)]},
        ])

        self.assertEqual(analytics.frames, 1)
        self.assertEqual(analytics.face_detections, 2)
        self.assertEqual(analytics.eye_frames, 1)
        self.assertEqual(analytics.smile_frames, 1)

    def test_save_uses_unique_timestamp_and_exports_frame_counts(self):
        analytics = SessionAnalytics()
        analytics.update([
            {"eyes": [], "smiles": []},
            {"eyes": [], "smiles": [(1, 2, 3, 4)]},
        ])

        with tempfile.TemporaryDirectory() as output_dir:
            with patch.object(config, "LOG_DIR", Path(output_dir)):
                path = analytics.save()

            self.assertRegex(path.name, r"session_\d{8}_\d{6}_\d{6}\.csv")
            with path.open(newline="", encoding="utf-8") as file:
                report = dict(csv.reader(file))

        self.assertEqual(report["Frames processed"], "1")
        self.assertEqual(report["Frames with eye detections"], "0")
        self.assertEqual(report["Frames with smile detections"], "1")

    def test_save_json_exports_versioned_desktop_metrics(self):
        analytics = SessionAnalytics()
        analytics.update([
            {"eyes": [(1, 2, 3, 4)], "smiles": [(1, 2, 3, 4)]},
        ])

        with tempfile.TemporaryDirectory() as output_dir:
            with patch.object(config, "LOG_DIR", Path(output_dir)):
                path = analytics.save_json()
            with path.open(encoding="utf-8") as file:
                payload = json.load(file)

        self.assertEqual(payload["schema_version"], 1)
        self.assertEqual(payload["frames_processed"], 1)
        self.assertEqual(payload["maximum_faces"], 1)
        self.assertEqual(payload["total_face_detections"], 1)
        self.assertEqual(payload["eye_detection_frames"], 1)
        self.assertEqual(payload["smile_detection_frames"], 1)


if __name__ == "__main__":
    unittest.main()
