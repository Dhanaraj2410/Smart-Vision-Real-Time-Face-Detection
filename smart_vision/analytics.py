import csv
import json
from datetime import datetime
from . import config


class SessionAnalytics:
    """Collect and export aggregate metrics for one application session."""

    def __init__(self):
        self.started_at = datetime.now()
        self.frames = 0
        self.max_faces = 0
        self.face_detections = 0
        self.smile_frames = 0
        self.eye_frames = 0

    def update(self, results):
        self.frames += 1
        count = len(results)
        self.max_faces = max(self.max_faces, count)
        self.face_detections += count
        self.eye_frames += any(item["eyes"] for item in results)
        self.smile_frames += any(item["smiles"] for item in results)

    def to_dict(self):
        """Return a JSON-serializable snapshot of this desktop session."""
        return {
            "started_at": self.started_at.isoformat(timespec="seconds"),
            "frames_processed": self.frames,
            "maximum_faces": self.max_faces,
            "total_face_detections": self.face_detections,
            "eye_detection_frames": self.eye_frames,
            "smile_detection_frames": self.smile_frames,
        }

    def save_json(self):
        """Save one desktop analytics snapshot as versioned JSON."""
        ended_at = datetime.now()
        path = config.LOG_DIR / (
            f"session_{self.started_at:%Y%m%d_%H%M%S_%f}.json"
        )
        payload = self.to_dict()
        payload["ended_at"] = ended_at.isoformat(timespec="seconds")
        payload["schema_version"] = 1
        with path.open("w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2)
        return path

    def save(self):
        ended_at = datetime.now()
        path = config.LOG_DIR / (
            f"session_{self.started_at:%Y%m%d_%H%M%S_%f}.csv"
        )
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["Metric", "Value"])
            writer.writerow([
                "Started", self.started_at.isoformat(timespec="seconds")
            ])
            writer.writerow(["Ended", ended_at.isoformat(timespec="seconds")])
            writer.writerow(["Frames processed", self.frames])
            writer.writerow(["Maximum faces in one frame", self.max_faces])
            writer.writerow([
                "Total face detections across frames", self.face_detections
            ])
            writer.writerow(["Frames with eye detections", self.eye_frames])
            writer.writerow(["Frames with smile detections", self.smile_frames])
        return path
