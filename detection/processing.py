import inspect
import time

import cv2

from smart_vision import config
from smart_vision.detector import BaseFaceDetector, FaceDetectorEngine
from smart_vision.tracker import FaceTracker


def resolve_box_color(color_key_or_hex):
    """Return a BGR tuple from a preset name or #RRGGBB hex string."""
    if not color_key_or_hex:
        return config.BOX_COLOR_PRESETS[config.DEFAULT_BOX_COLOR_KEY][1]
    if isinstance(color_key_or_hex, (tuple, list)) and len(color_key_or_hex) == 3:
        return tuple(int(c) for c in color_key_or_hex)
    normalized = str(color_key_or_hex).strip().lower()
    if normalized in config.BOX_COLOR_PRESETS:
        return config.BOX_COLOR_PRESETS[normalized][1]
    if normalized.startswith("#") and len(normalized) == 7:
        try:
            r = int(normalized[1:3], 16)
            g = int(normalized[3:5], 16)
            b = int(normalized[5:7], 16)
            return (b, g, r)
        except ValueError:
            pass
    return config.BOX_COLOR_PRESETS[config.DEFAULT_BOX_COLOR_KEY][1]


def _apply_privacy_blur(region, width, height, blur_mode="pixelate"):
    if not region.size or width < 1 or height < 1:
        return region
    if blur_mode == "gaussian":
        kernel_w = max(15, (width // 5) | 1)
        kernel_h = max(15, (height // 5) | 1)
        return cv2.GaussianBlur(region, (kernel_w, kernel_h), 0)
    reduced = cv2.resize(
        region,
        (max(1, width // 12), max(1, height // 12)),
    )
    return cv2.resize(
        reduced,
        (width, height),
        interpolation=cv2.INTER_NEAREST,
    )


def _scale_detections(results, scale_x, scale_y):
    if scale_x == 1.0 and scale_y == 1.0:
        return results
    scaled = []
    for item in results:
        x, y, w, h = item["box"]
        landmarks = [
            (int(round(lx * scale_x)), int(round(ly * scale_y)))
            for (lx, ly) in item.get("landmarks", [])
        ]
        eyes = [
            (
                int(round(ex * scale_x)),
                int(round(ey * scale_y)),
                max(1, int(round(ew * scale_x))),
                max(1, int(round(eh * scale_y))),
            )
            for (ex, ey, ew, eh) in item.get("eyes", [])
        ]
        smiles = [
            (
                int(round(sx * scale_x)),
                int(round(sy * scale_y)),
                max(1, int(round(sw * scale_x))),
                max(1, int(round(sh * scale_y))),
            )
            for (sx, sy, sw, sh) in item.get("smiles", [])
        ]
        scaled.append(
            {
                **item,
                "box": (
                    int(round(x * scale_x)),
                    int(round(y * scale_y)),
                    max(1, int(round(w * scale_x))),
                    max(1, int(round(h * scale_y))),
                ),
                "landmarks": landmarks,
                "eyes": eyes,
                "smiles": smiles,
            }
        )
    return scaled


class VisionFrameProcessor:
    """Run Smart Vision detection, tracking, and annotation on image or video frames."""

    def __init__(
        self,
        detector=None,
        model_name="yunet",
        confidence_threshold=config.DEFAULT_CONFIDENCE_THRESHOLD,
        min_face_size=40,
        box_color="sky",
        blur_mode="pixelate",
        landmarks_enabled=False,
        show_confidence=True,
    ):
        self.detector = detector or FaceDetectorEngine(preferred_model=model_name)
        self.tracker = FaceTracker()
        self.fps = 0.0
        self.confidence_threshold = float(confidence_threshold)
        self.min_face_size = int(min_face_size)
        self.box_color = resolve_box_color(box_color)
        self.blur_mode = blur_mode if blur_mode in {"pixelate", "gaussian"} else "pixelate"
        self.landmarks_enabled = bool(landmarks_enabled)
        self.show_confidence = bool(show_confidence)
        self._accepts_extended_args = self._check_extended_signature(self.detector)

    @staticmethod
    def _check_extended_signature(detector):
        if isinstance(detector, (FaceDetectorEngine, BaseFaceDetector)):
            return True
        try:
            sig = inspect.signature(detector.analyze)
            return "confidence_threshold" in sig.parameters
        except (TypeError, ValueError):
            return False

    def configure(
        self,
        *,
        model_name=None,
        confidence_threshold=None,
        min_face_size=None,
        box_color=None,
        blur_mode=None,
        landmarks_enabled=None,
        show_confidence=None,
    ):
        if model_name is not None and isinstance(self.detector, FaceDetectorEngine):
            self.detector.set_model(model_name)
        if confidence_threshold is not None:
            self.confidence_threshold = max(0.1, min(0.99, float(confidence_threshold)))
        if min_face_size is not None:
            self.min_face_size = max(16, min(400, int(min_face_size)))
        if box_color is not None:
            self.box_color = resolve_box_color(box_color)
        if blur_mode in {"pixelate", "gaussian"}:
            self.blur_mode = blur_mode
        if landmarks_enabled is not None:
            self.landmarks_enabled = bool(landmarks_enabled)
        if show_confidence is not None:
            self.show_confidence = bool(show_confidence)

    @property
    def active_model(self):
        return getattr(self.detector, "active_model", None) or getattr(
            self.detector, "model_key", "custom"
        )

    def _run_detector(self, frame, eyes_enabled, smiles_enabled, min_size_override=None):
        if self._accepts_extended_args:
            min_size = min_size_override if min_size_override is not None else self.min_face_size
            return self.detector.analyze(
                frame,
                detect_eyes=eyes_enabled,
                detect_smiles=smiles_enabled,
                confidence_threshold=self.confidence_threshold,
                min_face_size=(min_size, min_size),
            )
        return self.detector.analyze(
            frame,
            detect_eyes=eyes_enabled,
            detect_smiles=smiles_enabled,
        )

    def _render_annotations(
        self,
        rendered,
        results,
        face_ids,
        privacy_enabled,
        draw_hud=True,
        show_overlay_label=True,
    ):
        img_h, img_w = rendered.shape[:2]
        font_scale = max(0.48, min(0.9, img_w / 1100.0))
        thickness = max(2, int(round(img_w / 480.0)))
        structured = []

        for index, result in enumerate(results):
            x, y, width, height = result["box"]
            x = max(0, min(img_w - 1, x))
            y = max(0, min(img_h - 1, y))
            width = max(1, min(img_w - x, width))
            height = max(1, min(img_h - y, height))
            track_id = face_ids.get(index, index + 1)
            confidence = result.get("confidence")

            if privacy_enabled:
                region = rendered[y:y + height, x:x + width]
                if region.size:
                    rendered[y:y + height, x:x + width] = _apply_privacy_blur(
                        region, width, height, blur_mode=self.blur_mode
                    )
            else:
                cv2.rectangle(
                    rendered,
                    (x, y),
                    (x + width, y + height),
                    self.box_color,
                    thickness,
                )
                for eye_x, eye_y, eye_width, eye_height in result.get("eyes", []):
                    cv2.rectangle(
                        rendered,
                        (x + eye_x, y + eye_y),
                        (x + eye_x + eye_width, y + eye_y + eye_height),
                        (34, 197, 94),
                        max(1, thickness - 1),
                    )
                smile_top = y + int(height * 0.45)
                for sx, sy, sw, sh in result.get("smiles", []):
                    cv2.rectangle(
                        rendered,
                        (x + sx, smile_top + sy),
                        (x + sx + sw, smile_top + sy + sh),
                        (68, 68, 239),
                        max(1, thickness - 1),
                    )
                if self.landmarks_enabled:
                    for lx, ly in result.get("landmarks", []):
                        if 0 <= lx < img_w and 0 <= ly < img_h:
                            cv2.circle(
                                rendered,
                                (lx, ly),
                                max(2, thickness + 1),
                                (245, 158, 11),
                                -1,
                            )

            if show_overlay_label:
                label = f"ID {track_id}"
                if self.show_confidence and confidence is not None:
                    label = f"{label} ({confidence * 100:.0f}%)"
                (tw, th), baseline = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness - 1)
                )
                label_y = max(th + 8, y - 6)
                bg_top = max(0, label_y - th - 6)
                bg_right = min(img_w, x + tw + 10)
                cv2.rectangle(
                    rendered,
                    (x, bg_top),
                    (bg_right, label_y + baseline),
                    self.box_color,
                    -1,
                )
                cv2.putText(
                    rendered,
                    label,
                    (x + 5, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    (255, 255, 255),
                    max(1, thickness - 1),
                    cv2.LINE_AA,
                )

            structured.append(
                {
                    "track_id": track_id,
                    "box": [x, y, width, height],
                    "confidence": confidence,
                    "landmarks": result.get("landmarks", []),
                    "eye_count": len(result.get("eyes", [])),
                    "smile_count": len(result.get("smiles", [])),
                }
            )

        if draw_hud:
            cv2.putText(
                rendered,
                f"Faces: {len(results)}  FPS: {self.fps:.1f}",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
        return structured

    def process(
        self,
        frame,
        faces_enabled,
        eyes_enabled,
        smiles_enabled,
        privacy_enabled,
    ):
        """Process one live stream frame (downscaled to max 640x480 for speed)."""
        frame_height, frame_width = frame.shape[:2]
        scale = min(1.0, 640 / frame_width, 480 / frame_height)
        if scale < 1:
            frame = cv2.resize(
                frame,
                (int(frame_width * scale), int(frame_height * scale)),
                interpolation=cv2.INTER_AREA,
            )
        started = time.perf_counter()
        results = (
            self._run_detector(frame, eyes_enabled, smiles_enabled)
            if faces_enabled
            else []
        )
        face_ids = self.tracker.update([item["box"] for item in results])
        rendered = frame.copy()

        elapsed = max(time.perf_counter() - started, 1e-6)
        instant_fps = 1.0 / elapsed
        self.fps = (
            instant_fps if self.fps == 0 else 0.85 * self.fps + 0.15 * instant_fps
        )
        structured = self._render_annotations(
            rendered,
            results,
            face_ids,
            privacy_enabled=privacy_enabled,
            draw_hud=True,
        )
        stats = {
            "face_count": len(results),
            "eye_count": sum(len(item.get("eyes", [])) for item in results),
            "smile_count": sum(len(item.get("smiles", [])) for item in results),
            "fps": self.fps,
            "processing_time_ms": round(elapsed * 1000.0, 2),
            "model_used": self.active_model,
            "detections": structured,
        }
        return rendered, stats

    def process_highres(
        self,
        frame,
        *,
        faces_enabled=True,
        eyes_enabled=True,
        smiles_enabled=True,
        privacy_enabled=False,
        max_detect_dim=960,
        draw_hud=False,
        reset_tracker=False,
    ):
        """Detect on an optimized scale and annotate at the frame's output resolution."""
        if reset_tracker:
            self.tracker = FaceTracker()

        orig_h, orig_w = frame.shape[:2]
        detect_scale = min(1.0, max_detect_dim / max(orig_w, orig_h))
        if detect_scale < 1.0:
            detect_w = max(16, int(round(orig_w * detect_scale)))
            detect_h = max(16, int(round(orig_h * detect_scale)))
            detect_frame = cv2.resize(
                frame, (detect_w, detect_h), interpolation=cv2.INTER_AREA
            )
            min_size_scaled = max(16, int(round(self.min_face_size * detect_scale)))
        else:
            detect_frame = frame
            detect_w, detect_h = orig_w, orig_h
            min_size_scaled = self.min_face_size

        started = time.perf_counter()
        raw_results = (
            self._run_detector(
                detect_frame,
                eyes_enabled,
                smiles_enabled,
                min_size_override=min_size_scaled,
            )
            if faces_enabled
            else []
        )
        scale_x = orig_w / float(detect_w)
        scale_y = orig_h / float(detect_h)
        results = _scale_detections(raw_results, scale_x, scale_y)

        face_ids = self.tracker.update([item["box"] for item in results])
        rendered = frame.copy()

        elapsed = max(time.perf_counter() - started, 1e-6)
        instant_fps = 1.0 / elapsed
        self.fps = (
            instant_fps if self.fps == 0 else 0.85 * self.fps + 0.15 * instant_fps
        )
        structured = self._render_annotations(
            rendered,
            results,
            face_ids,
            privacy_enabled=privacy_enabled,
            draw_hud=draw_hud,
        )
        stats = {
            "face_count": len(results),
            "eye_count": sum(len(item.get("eyes", [])) for item in results),
            "smile_count": sum(len(item.get("smiles", [])) for item in results),
            "fps": self.fps,
            "processing_time_ms": round(elapsed * 1000.0, 2),
            "model_used": self.active_model,
            "detections": structured,
        }
        return rendered, stats
