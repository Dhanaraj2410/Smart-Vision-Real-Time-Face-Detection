from pathlib import Path
import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"
SCREENSHOT_DIR = OUTPUT_DIR / "screenshots"
RECORDING_DIR = OUTPUT_DIR / "recordings"
LOG_DIR = OUTPUT_DIR / "logs"
WEIGHTS_DIR = PROJECT_ROOT / "smart_vision" / "weights"

for folder in (SCREENSHOT_DIR, RECORDING_DIR, LOG_DIR):
    folder.mkdir(parents=True, exist_ok=True)

CASCADE_DIR = cv2.data.haarcascades
FACE_CASCADE = CASCADE_DIR + "haarcascade_frontalface_default.xml"
FACE_ALTERNATE_CASCADE = CASCADE_DIR + "haarcascade_frontalface_alt2.xml"
EYE_CASCADE = CASCADE_DIR + "haarcascade_eye.xml"
EYE_GLASSES_CASCADE = CASCADE_DIR + "haarcascade_eye_tree_eyeglasses.xml"
SMILE_CASCADE = CASCADE_DIR + "haarcascade_smile.xml"

YUNET_MODEL_PATH = WEIGHTS_DIR / "face_detection_yunet_2023mar.onnx"
YUNET_MODEL_INFO = {
    "name": "OpenCV YuNet (2023mar)",
    "source": "OpenCV Zoo (opencv/opencv_zoo)",
    "license": "MIT",
    "weights_file": "face_detection_yunet_2023mar.onnx",
    "limitations": (
        "Optimized for near-frontal and moderate-angle faces. Extreme profile "
        "angles, heavy occlusion, very small faces (<20px), or severe motion "
        "blur can reduce recall."
    ),
}

CAMERA_INDEX = 0
WINDOW_NAME = "Smart Vision | Real-Time Analysis"
FACE_SCALE_FACTOR = 1.1
FACE_MIN_NEIGHBORS = 4
MIN_FACE_SIZE = (40, 40)
DEFAULT_CONFIDENCE_THRESHOLD = 0.60
DEFAULT_UPLOAD_MIN_FACE_SIZE = 16
DEFAULT_UPLOAD_CONFIDENCE_THRESHOLD = 0.45
DEFAULT_VIDEO_MIN_FACE_SIZE = 24
DEFAULT_VIDEO_CONFIDENCE_THRESHOLD = 0.50
YUNET_NMS_THRESHOLD = 0.30
YUNET_TOP_K = 5000
EYE_SCALE_FACTOR = 1.1
EYE_MIN_SIZE = (12, 12)
EYE_MIN_NEIGHBORS = 3
SMILE_MIN_NEIGHBORS = 10
SMILE_SCALE_FACTOR = 1.3
SMILE_MIN_SIZE = (20, 15)

BOX_COLOR_PRESETS = {
    "sky": ("Sky Blue", (233, 165, 14)),       # BGR for #0ea5e9
    "indigo": ("Indigo", (229, 70, 79)),       # BGR for #4f46e5
    "emerald": ("Emerald", (129, 185, 16)),    # BGR for #10b981
    "amber": ("Amber", (11, 158, 245)),        # BGR for #f59e0b
    "rose": ("Rose", (94, 63, 244)),           # BGR for #f43f5e
    "cyan": ("Classic Cyan", (255, 220, 0)),   # BGR for #00dcff
}
DEFAULT_BOX_COLOR_KEY = "sky"
