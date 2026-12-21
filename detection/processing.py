import inspect
import logging
import threading
import time

import cv2

from smart_vision import config
from smart_vision.detector import BaseFaceDetector, FaceDetectorEngine
from smart_vision.tracker import FaceTracker

logger = logging.getLogger(__name__)

PROCESSING_PROFILES = {
    "balanced": {"max_detect_dim": 1280, "tile_size": 1280, "tile_overlap": 0.20},
    "high_accuracy": {
        "max_detect_dim": 1280,
        "tile_size": 768,
        "tile_overlap": 0.25,
    },
    "fast": {"max_detect_dim": 720, "tile_size": 1280, "tile_overlap": 0.15},
}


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


def draw_face_box(frame, x, y, width, height, color):
    thickness = max(4, min(8, int(round(min(width, height) / 10.0))))
    start = (x, y)
    end = (x + width - 1, y + height - 1)
    cv2.rectangle(frame, start, end, (0, 0, 0), thickness + 4, cv2.LINE_AA)
    cv2.rectangle(frame, start, end, color, thickness, cv2.LINE_AA)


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
        left = int(round(x * scale_x))
        top = int(round(y * scale_y))
        right = int(round((x + w) * scale_x))
        bottom = int(round((y + h) * scale_y))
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
                    left,
                    top,
                    max(1, right - left),
                    max(1, bottom - top),
                ),
                "landmarks": landmarks,
                "eyes": eyes,
                "smiles": smiles,
            }
        )
    return scaled


def _tile_starts(length, tile_size, overlap):
    if length <= tile_size:
        return [0]
    stride = max(1, int(round(tile_size * (1.0 - overlap))))
    starts = list(range(0, length - tile_size + 1, stride))
    final_start = length - tile_size
    if starts[-1] != final_start:
        starts.append(final_start)
    return starts


def _offset_detections(results, offset_x, offset_y):
    offset = []
    for item in results:
        x, y, width, height = item["box"]
        offset.append(
            {
                **item,
                "box": (x + offset_x, y + offset_y, width, height),
                "landmarks": [
                    (x_pos + offset_x, y_pos + offset_y)
                    for x_pos, y_pos in item.get("landmarks", [])
                ],
            }
        )
    return offset


def _suppress_duplicate_detections(results, iou_threshold=0.45):
    def score(item):
        confidence = item.get("confidence")
        _, _, width, height = item["box"]
        return (
            float(confidence) if confidence is not None else 0.0,
            width * height,
        )

    ordered = sorted(results, key=score, reverse=True)
    kept = []
    for candidate in ordered:
        x1, y1, width1, height1 = candidate["box"]
        right1, bottom1 = x1 + width1, y1 + height1
        is_duplicate = False
        for existing in kept:
            x2, y2, width2, height2 = existing["box"]
            intersection_w = max(0, min(right1, x2 + width2) - max(x1, x2))
            intersection_h = max(0, min(bottom1, y2 + height2) - max(y1, y2))
            intersection = intersection_w * intersection_h
            union = width1 * height1 + width2 * height2 - intersection
            if union and intersection / union >= iou_threshold:
                is_duplicate = True
                break
        if not is_duplicate:
            kept.append(candidate)
    return kept


class VisionFrameProcessor:
    """Run Smart Vision detection, tracking, and annotation on image or video frames."""

    def __init__(
        self,
        detector=None,
        model_name="yunet",
        confidence_threshold=config.DEFAULT_CONFIDENCE_THRESHOLD,
        min_face_size=config.MIN_FACE_SIZE[0],
        box_color="sky",
        blur_mode="pixelate",
        landmarks_enabled=False,
        show_confidence=True,
        draw_privacy_boxes=False,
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
        self.draw_privacy_boxes = bool(draw_privacy_boxes)
        self._lock = threading.RLock()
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
        draw_privacy_boxes=None,
    ):
        with self._lock:
            if model_name is not None and isinstance(self.detector, FaceDetectorEngine):
                self.detector.set_model(model_name)
            if confidence_threshold is not None:
                self.confidence_threshold = max(0.1, min(0.99, float(confidence_threshold)))
            if min_face_size is not None:
                self.min_face_size = max(8, min(400, int(min_face_size)))
            if box_color is not None:
                self.box_color = resolve_box_color(box_color)
            if blur_mode in {"pixelate", "gaussian"}:
                self.blur_mode = blur_mode
            if landmarks_enabled is not None:
                self.landmarks_enabled = bool(landmarks_enabled)
            if show_confidence is not None:
                self.show_confidence = bool(show_confidence)
            if draw_privacy_boxes is not None:
                self.draw_privacy_boxes = bool(draw_privacy_boxes)

    @property
    def active_model(self):
        with self._lock:
            return getattr(self.detector, "active_model", None) or getattr(
                self.detector, "model_key", "custom"
            )

    def _run_detector(self, frame, eyes_enabled, smiles_enabled, min_size_override=None):
        with self._lock:
            detector = self.detector
            confidence_threshold = self.confidence_threshold
            min_size = min_size_override if min_size_override is not None else self.min_face_size
            if self._accepts_extended_args:
                return detector.analyze(
                    frame,
                    detect_eyes=eyes_enabled,
                    detect_smiles=smiles_enabled,
                    confidence_threshold=confidence_threshold,
                    min_face_size=(min_size, min_size),
                )
            return detector.analyze(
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
        draw_privacy_boxes=False,
    ):
        img_h, img_w = rendered.shape[:2]
        font_scale = max(0.48, min(0.9, img_w / 1100.0))
        thickness = max(3, min(4, int(round(img_w / 480.0))))
        structured = []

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
            if not privacy_enabled or draw_privacy_boxes:
                draw_face_box(
                    rendered,
                    x,
                    y,
                    width,
                    height,
                    self.box_color,
                )
            if not privacy_enabled:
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
                label_x = x if x + tw + 10 <= img_w else max(0, x - tw - 10)
                bg_right = min(img_w - 1, label_x + tw + 10)
                cv2.rectangle(
                    rendered,
                    (label_x, bg_top),
                    (bg_right, label_y + baseline),
                    self.box_color,
                    -1,
                )
                cv2.putText(
                    rendered,
                    label,
                    (label_x + 5, label_y),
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

        return structured

    def process(
        self,
        frame,
        faces_enabled,
        eyes_enabled,
        smiles_enabled,
        privacy_enabled,
    ):
        """Process a live frame, limiting detector input to 960 px on its long side."""
        frame_height, frame_width = frame.shape[:2]
        scale = min(1.0, 960 / max(frame_width, frame_height))
        if scale < 1:
            target_width = max(2, int(frame_width * scale) & ~1)
            target_height = max(2, int(frame_height * scale) & ~1)
            frame = cv2.resize(
                frame,
                (target_width, target_height),
                interpolation=cv2.INTER_AREA,
            )
        started = time.perf_counter()
        min_size_scaled = max(8, int(round(self.min_face_size * scale)))
        results = (
            self._run_detector(
                frame,
                eyes_enabled,
                smiles_enabled,
                min_size_override=min_size_scaled,
            )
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
            draw_privacy_boxes=self.draw_privacy_boxes,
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
        max_detect_dim=None,
        small_face_mode=True,
        processing_mode="balanced",
        draw_hud=False,
        reset_tracker=False,
        draw_privacy_boxes=False,
    ):
        """Detect at multiple scales and optionally tile native-resolution frames."""
        if reset_tracker:
            self.tracker = FaceTracker()

        orig_h, orig_w = frame.shape[:2]
        profile = PROCESSING_PROFILES.get(
            processing_mode, PROCESSING_PROFILES["balanced"]
        )
        detect_limit = profile["max_detect_dim"]
        if max_detect_dim is not None:
            detect_limit = min(max_detect_dim, detect_limit)
        detect_scale = min(1.0, detect_limit / max(orig_w, orig_h))
        if detect_scale < 1.0:
            detect_w = max(16, int(round(orig_w * detect_scale)))
            detect_h = max(16, int(round(orig_h * detect_scale)))
            detect_frame = cv2.resize(
                frame, (detect_w, detect_h), interpolation=cv2.INTER_AREA
            )
            min_size_scaled = max(8, int(round(self.min_face_size * detect_scale)))
        else:
            detect_frame = frame
            detect_w, detect_h = orig_w, orig_h
            min_size_scaled = self.min_face_size

        started = time.perf_counter()
        logger.debug(
            "Processing %dx%d frame with %s (profile=%s, small_face_mode=%s).",
            orig_w,
            orig_h,
            self.active_model,
            processing_mode,
            small_face_mode,
        )
        raw_results = []
        if faces_enabled:
            raw_results.extend(
                _scale_detections(
                    self._run_detector(
                        detect_frame,
                        eyes_enabled,
                        smiles_enabled,
                        min_size_override=min_size_scaled,
                    ),
                    orig_w / float(detect_w),
                    orig_h / float(detect_h),
                )
            )

        tile_count = 0
        tile_size = profile["tile_size"]
        tile_overlap = profile["tile_overlap"]
        if faces_enabled and small_face_mode and max(orig_w, orig_h) > tile_size:
            stride_x = _tile_starts(orig_w, tile_size, tile_overlap)
            stride_y = _tile_starts(orig_h, tile_size, tile_overlap)
            for tile_y in stride_y:
                for tile_x in stride_x:
                    tile = frame[
                        tile_y:min(tile_y + tile_size, orig_h),
                        tile_x:min(tile_x + tile_size, orig_w),
                    ]
                    if tile.shape[0] < 16 or tile.shape[1] < 16:
                        continue
                    tile_count += 1
                    raw_results.extend(
                        _offset_detections(
                            self._run_detector(
                                tile,
                                eyes_enabled,
                                smiles_enabled,
                                min_size_override=self.min_face_size,
                            ),
                            tile_x,
                            tile_y,
                        )
                    )

        results = _suppress_duplicate_detections(raw_results)
        logger.debug(
            "Detection finished for %dx%d frame: %d detections from %d tiles.",
            orig_w,
            orig_h,
            len(results),
            tile_count,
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
            draw_hud=draw_hud,
            draw_privacy_boxes=draw_privacy_boxes,
        )
        stats = {
            "face_count": len(results),
            "eye_count": sum(len(item.get("eyes", [])) for item in results),
            "smile_count": sum(len(item.get("smiles", [])) for item in results),
            "fps": self.fps,
            "processing_time_ms": round(elapsed * 1000.0, 2),
            "model_used": self.active_model,
            "processing_mode": processing_mode,
            "small_face_mode": bool(small_face_mode),
            "tile_count": tile_count,
            "detections": structured,
        }
        return rendered, stats
