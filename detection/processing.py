import time

import cv2

from smart_vision.detector import VisionDetector
from smart_vision.tracker import CentroidTracker


class VisionFrameProcessor:
    """Run existing Smart Vision detection logic on one decoded video frame."""

    def __init__(self, detector=None):
        self.detector = detector or VisionDetector()
        self.tracker = CentroidTracker()
        self.fps = 0.0

    def process(
        self,
        frame,
        faces_enabled,
        eyes_enabled,
        smiles_enabled,
        privacy_enabled,
    ):
        frame_height, frame_width = frame.shape[:2]
        scale = min(1.0, 1280 / frame_width, 720 / frame_height)
        if scale < 1:
            frame = cv2.resize(
                frame,
                (int(frame_width * scale), int(frame_height * scale)),
                interpolation=cv2.INTER_AREA,
            )
        started = time.perf_counter()
        results = (
            self.detector.analyze(
                frame,
                detect_eyes=eyes_enabled,
                detect_smiles=smiles_enabled,
            )
            if faces_enabled
            else []
        )
        face_ids = self.tracker.update([item["box"] for item in results])
        rendered = frame.copy()

        for index, result in enumerate(results):
            x, y, width, height = result["box"]
            if privacy_enabled:
                region = rendered[y:y + height, x:x + width]
                if region.size:
                    reduced = cv2.resize(
                        region,
                        (max(1, width // 12), max(1, height // 12)),
                    )
                    rendered[y:y + height, x:x + width] = cv2.resize(
                        reduced,
                        (width, height),
                        interpolation=cv2.INTER_NEAREST,
                    )
            else:
                cv2.rectangle(
                    rendered,
                    (x, y),
                    (x + width, y + height),
                    (255, 120, 0),
                    2,
                )
                for eye_x, eye_y, eye_width, eye_height in result["eyes"]:
                    cv2.rectangle(
                        rendered,
                        (x + eye_x, y + eye_y),
                        (x + eye_x + eye_width, y + eye_y + eye_height),
                        (0, 220, 0),
                        2,
                    )
                smile_top = y + int(height * 0.45)
                for sx, sy, sw, sh in result["smiles"]:
                    cv2.rectangle(
                        rendered,
                        (x + sx, smile_top + sy),
                        (x + sx + sw, smile_top + sy + sh),
                        (0, 0, 255),
                        2,
                    )

            cv2.putText(
                rendered,
                f"Face ID: {face_ids[index]}",
                (x, max(22, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

        elapsed = max(time.perf_counter() - started, 1e-6)
        instant_fps = 1.0 / elapsed
        self.fps = (
            instant_fps if self.fps == 0 else 0.85 * self.fps + 0.15 * instant_fps
        )
        stats = {
            "face_count": len(results),
            "eye_count": sum(len(item["eyes"]) for item in results),
            "smile_count": sum(len(item["smiles"]) for item in results),
            "fps": self.fps,
        }
        cv2.putText(
            rendered,
            f"Faces: {stats['face_count']}  FPS: {self.fps:.1f}",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return rendered, stats
