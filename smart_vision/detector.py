from abc import ABC, abstractmethod
import logging
from pathlib import Path
import threading

import cv2
import numpy as np

from . import config

logger = logging.getLogger(__name__)


class BaseFaceDetector(ABC):
    """Consistent interface for modular Smart Vision face detectors."""

    model_key = "base"
    display_name = "Base Detector"
    supports_confidence = False
    supports_landmarks = False

    @abstractmethod
    def analyze(
        self,
        frame,
        detect_eyes=True,
        detect_smiles=True,
        confidence_threshold=config.DEFAULT_CONFIDENCE_THRESHOLD,
        min_face_size=config.MIN_FACE_SIZE,
    ):
        """Return a list of detection dicts for a BGR frame."""


class FeatureAnalyzerMixin:
    """Shared Haar-based eye and lower-face smile-pattern inspection."""

    def _init_feature_cascades(self):
        self.eye = cv2.CascadeClassifier(config.EYE_CASCADE)
        self.eye_with_glasses = cv2.CascadeClassifier(config.EYE_GLASSES_CASCADE)
        self.smile = cv2.CascadeClassifier(config.SMILE_CASCADE)
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        if (
            self.eye.empty()
            or self.eye_with_glasses.empty()
            or self.smile.empty()
        ):
            raise RuntimeError(
                "Could not load eye or smile Haar Cascade files. "
                "Reinstall opencv-python or check your OpenCV installation."
            )

    def _detect_face_features(self, gray_frame, box, detect_eyes, detect_smiles):
        x, y, w, h = box
        img_h, img_w = gray_frame.shape[:2]
        x0 = max(0, x)
        y0 = max(0, y)
        x1 = min(img_w, x + w)
        y1 = min(img_h, y + h)
        if x1 <= x0 or y1 <= y0:
            return [], []

        face_gray = gray_frame[y0:y1, x0:x1]
        eyes = []
        smiles = []

        if detect_eyes and face_gray.size:
            for eye_cascade in (self.eye, self.eye_with_glasses):
                detected_eyes = eye_cascade.detectMultiScale(
                    face_gray,
                    scaleFactor=config.EYE_SCALE_FACTOR,
                    minNeighbors=config.EYE_MIN_NEIGHBORS,
                    minSize=config.EYE_MIN_SIZE,
                )
                if len(detected_eyes):
                    eyes = [
                        (int(ex), int(ey), int(ew), int(eh))
                        for (ex, ey, ew, eh) in detected_eyes
                    ]
                    break

        if detect_smiles and face_gray.size:
            # Search mostly in the lower part of the face to reduce false positives.
            lower_face = face_gray[int((y1 - y0) * 0.45):, :]
            if lower_face.size:
                detected_smiles = self.smile.detectMultiScale(
                    lower_face,
                    scaleFactor=config.SMILE_SCALE_FACTOR,
                    minNeighbors=config.SMILE_MIN_NEIGHBORS,
                    minSize=config.SMILE_MIN_SIZE,
                )
                smiles = [
                    (int(sx), int(sy), int(sw), int(sh))
                    for (sx, sy, sw, sh) in detected_smiles
                ]

        return eyes, smiles


class VisionDetector(FeatureAnalyzerMixin, BaseFaceDetector):
    """Detect faces and optional eye and smile patterns using Haar Cascades."""

    model_key = "haar"
    display_name = "OpenCV Haar Cascade"
    supports_confidence = False
    supports_landmarks = False

    def __init__(self):
        self.face = cv2.CascadeClassifier(config.FACE_CASCADE)
        self.alternate_face = cv2.CascadeClassifier(config.FACE_ALTERNATE_CASCADE)
        self._init_feature_cascades()

        if self.face.empty() or self.alternate_face.empty():
            raise RuntimeError(
                "Could not load one or more Haar Cascade files. "
                "Reinstall opencv-python or check your OpenCV installation."
            )

    def analyze(
        self,
        frame,
        detect_eyes=True,
        detect_smiles=True,
        confidence_threshold=config.DEFAULT_CONFIDENCE_THRESHOLD,
        min_face_size=config.MIN_FACE_SIZE,
    ):
        """Return face boxes and feature boxes relative to each face."""
        if frame is None or not frame.size:
            return []

        if isinstance(min_face_size, int):
            min_size = (max(8, min_face_size), max(8, min_face_size))
        else:
            min_size = (
                max(8, int(min_face_size[0])),
                max(8, int(min_face_size[1])),
            )

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = self.clahe.apply(gray)

        faces = self.face.detectMultiScale(
            gray,
            scaleFactor=config.FACE_SCALE_FACTOR,
            minNeighbors=config.FACE_MIN_NEIGHBORS,
            minSize=min_size,
        )
        if not len(faces):
            faces = self.alternate_face.detectMultiScale(
                gray,
                scaleFactor=config.FACE_SCALE_FACTOR,
                minNeighbors=config.FACE_MIN_NEIGHBORS,
                minSize=min_size,
            )

        results = []
        for (x, y, w, h) in faces:
            box = (int(x), int(y), int(w), int(h))
            eyes, smiles = self._detect_face_features(
                gray,
                box,
                detect_eyes=detect_eyes,
                detect_smiles=detect_smiles,
            )
            results.append(
                {
                    "box": box,
                    "confidence": None,
                    "landmarks": [],
                    "eyes": eyes,
                    "smiles": smiles,
                    "model": self.model_key,
                }
            )
        return results


HaarFaceDetector = VisionDetector


class YuNetFaceDetector(FeatureAnalyzerMixin, BaseFaceDetector):
    """Modern CNN-based OpenCV YuNet face detector with 5 facial landmarks."""

    model_key = "yunet"
    display_name = "OpenCV YuNet (ONNX)"
    supports_confidence = True
    supports_landmarks = True

    def __init__(self, model_path=None):
        self.model_path = Path(model_path or config.YUNET_MODEL_PATH)
        if not hasattr(cv2, "FaceDetectorYN"):
            raise RuntimeError("OpenCV build does not include FaceDetectorYN.")
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"YuNet model weights were not found at {self.model_path}."
            )
        logger.info("Loading YuNet face detector weights from %s.", self.model_path)
        self._init_feature_cascades()
        self._lock = threading.Lock()
        self._detector = cv2.FaceDetectorYN.create(
            str(self.model_path),
            "",
            (320, 320),
            config.DEFAULT_CONFIDENCE_THRESHOLD,
            config.YUNET_NMS_THRESHOLD,
            config.YUNET_TOP_K,
        )
        if self._detector is None:
            raise RuntimeError("Could not initialize OpenCV YuNet detector.")

    def analyze(
        self,
        frame,
        detect_eyes=True,
        detect_smiles=True,
        confidence_threshold=config.DEFAULT_CONFIDENCE_THRESHOLD,
        min_face_size=config.MIN_FACE_SIZE,
    ):
        """Detect faces, confidence scores, 5 landmarks, and optional features."""
        if frame is None or not frame.size:
            return []

        height, width = frame.shape[:2]
        if height < 16 or width < 16:
            return []

        min_dim = (
            int(min_face_size)
            if isinstance(min_face_size, int)
            else min(int(min_face_size[0]), int(min_face_size[1]))
        )
        threshold = float(max(0.1, min(0.99, confidence_threshold)))

        with self._lock:
            self._detector.setInputSize((width, height))
            self._detector.setScoreThreshold(threshold)
            _, raw_faces = self._detector.detect(frame)

        if raw_faces is None or not len(raw_faces):
            return []

        gray = None
        if detect_eyes or detect_smiles:
            gray = self.clahe.apply(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))

        results = []
        for row in raw_faces:
            rx, ry, rw, rh = row[:4]
            x = max(0, int(round(float(rx))))
            y = max(0, int(round(float(ry))))
            right = min(width, int(round(float(rx + rw))))
            bottom = min(height, int(round(float(ry + rh))))
            if right <= x or bottom <= y:
                continue
            w = right - x
            h = bottom - y
            if w < min_dim or h < min_dim:
                continue

            confidence = float(row[14]) if len(row) > 14 else float(row[-1])
            landmarks = [
                (
                    max(0, min(width - 1, int(round(float(row[index]))))),
                    max(0, min(height - 1, int(round(float(row[index + 1]))))),
                )
                for index in (4, 6, 8, 10, 12)
            ]
            eyes, smiles = (
                self._detect_face_features(
                    gray,
                    (x, y, w, h),
                    detect_eyes=detect_eyes,
                    detect_smiles=detect_smiles,
                )
                if gray is not None
                else ([], [])
            )
            results.append(
                {
                    "box": (x, y, w, h),
                    "confidence": round(confidence, 4),
                    "landmarks": landmarks,
                    "eyes": eyes,
                    "smiles": smiles,
                    "model": self.model_key,
                }
            )
        return results


class FaceDetectorEngine:
    """Modular detector selector with graceful fallback when weights are absent."""

    AVAILABLE_MODELS = (
        ("yunet", "OpenCV YuNet (ONNX)"),
        ("haar", "OpenCV Haar Cascade"),
    )

    def __init__(self, preferred_model="yunet", yunet_model_path=None):
        self.preferred_model = (preferred_model or "yunet").lower()
        self.yunet_model_path = yunet_model_path
        self.fallback_reason = None
        self.detector = self._build_detector(self.preferred_model)

    def _build_detector(self, model_name):
        if model_name == "yunet":
            try:
                return YuNetFaceDetector(model_path=self.yunet_model_path)
            except (FileNotFoundError, RuntimeError, cv2.error) as exc:
                self.fallback_reason = str(exc)
                logger.warning(
                    "YuNet unavailable (%s); falling back to Haar Cascade.",
                    exc,
                )
                return HaarFaceDetector()
        return HaarFaceDetector()

    @property
    def active_model(self):
        return self.detector.model_key

    @property
    def display_name(self):
        return self.detector.display_name

    @property
    def supports_confidence(self):
        return self.detector.supports_confidence

    @property
    def supports_landmarks(self):
        return self.detector.supports_landmarks

    def set_model(self, model_name):
        normalized = (model_name or "yunet").lower()
        if normalized not in {"yunet", "haar"}:
            normalized = "yunet"
        if normalized == self.detector.model_key and not self.fallback_reason:
            return
        self.preferred_model = normalized
        self.fallback_reason = None
        self.detector = self._build_detector(normalized)

    def analyze(
        self,
        frame,
        detect_eyes=True,
        detect_smiles=True,
        confidence_threshold=config.DEFAULT_CONFIDENCE_THRESHOLD,
        min_face_size=config.MIN_FACE_SIZE,
    ):
        return self.detector.analyze(
            frame,
            detect_eyes=detect_eyes,
            detect_smiles=detect_smiles,
            confidence_threshold=confidence_threshold,
            min_face_size=min_face_size,
        )


def assess_image_quality(frame):
    """Compute basic brightness, contrast, and sharpness for grayscale or BGR."""
    if frame is None or not frame.size:
        return {
            "sharpness": 0.0,
            "brightness": 0.0,
            "contrast": 0.0,
            "quality_label": "Unknown",
            "warnings": ["Empty image frame."],
        }
    if frame.ndim == 2:
        gray = frame
    elif frame.ndim == 3 and frame.shape[2] == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError("Image quality assessment expects a grayscale or BGR frame.")
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))

    warnings = []
    if brightness < 55:
        warnings.append("Low lighting detected; face recall may decrease.")
    elif brightness > 215:
        warnings.append("Image appears overexposed.")
    if sharpness < 45:
        warnings.append("Image appears soft or motion-blurred.")
    if contrast < 25:
        warnings.append("Low visual contrast.")

    if not warnings and sharpness >= 90:
        label = "Good"
    elif len(warnings) <= 1:
        label = "Fair"
    else:
        label = "Challenging"

    return {
        "sharpness": round(sharpness, 1),
        "brightness": round(brightness, 1),
        "contrast": round(contrast, 1),
        "quality_label": label,
        "warnings": warnings,
    }


def align_face(frame, box, landmarks, padding_ratio=0.15):
    """Rotate frame around the eye midpoint so detected eyes lie horizontally."""
    if frame is None or not frame.size or not landmarks or len(landmarks) < 2:
        return None
    try:
        x, y, w, h = (int(value) for value in box)
    except (TypeError, ValueError):
        return None
    if w <= 0 or h <= 0:
        return None

    right_eye, left_eye = landmarks[0], landmarks[1]
    dx = float(left_eye[0] - right_eye[0])
    dy = float(left_eye[1] - right_eye[1])
    if abs(dx) < 1e-3 and abs(dy) < 1e-3:
        return None

    angle = float(np.degrees(np.arctan2(dy, dx)))
    eye_center = (
        (float(right_eye[0]) + float(left_eye[0])) / 2.0,
        (float(right_eye[1]) + float(left_eye[1])) / 2.0,
    )
    img_h, img_w = frame.shape[:2]
    matrix = cv2.getRotationMatrix2D(eye_center, angle, 1.0)
    rotated = cv2.warpAffine(
        frame,
        matrix,
        (img_w, img_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    pad_x = int(w * padding_ratio)
    pad_y = int(h * padding_ratio)
    x0 = max(0, x - pad_x)
    y0 = max(0, y - pad_y)
    x1 = max(0, min(img_w, x + w + pad_x))
    y1 = max(0, min(img_h, y + h + pad_y))
    if x0 >= x1 or y0 >= y1:
        return None
    crop = rotated[y0:y1, x0:x1]
    return crop if crop.size else None


def extract_face_crops(frame, results, padding_ratio=0.15, max_crops=12, align=False):
    """Return tightly padded BGR crops (optionally eye-aligned) for detected faces."""
    if frame is None or not frame.size:
        return []
    img_h, img_w = frame.shape[:2]
    crops = []
    for index, item in enumerate(results[:max_crops]):
        try:
            x, y, w, h = (int(value) for value in item["box"])
        except (KeyError, TypeError, ValueError):
            continue
        if w <= 0 or h <= 0:
            continue
        aligned_crop = None
        if align and item.get("landmarks"):
            aligned_crop = align_face(
                frame, (x, y, w, h), item["landmarks"], padding_ratio=padding_ratio
            )
        if aligned_crop is not None:
            crops.append({"index": index, "image": aligned_crop, "aligned": True})
            continue
        pad_x = int(w * padding_ratio)
        pad_y = int(h * padding_ratio)
        x0 = max(0, x - pad_x)
        y0 = max(0, y - pad_y)
        x1 = max(0, min(img_w, x + w + pad_x))
        y1 = max(0, min(img_h, y + h + pad_y))
        if x0 >= x1 or y0 >= y1:
            continue
        crop = frame[y0:y1, x0:x1]
        if crop.size:
            crops.append({"index": index, "image": crop, "aligned": False})
    return crops
