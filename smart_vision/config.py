from pathlib import Path
import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"
SCREENSHOT_DIR = OUTPUT_DIR / "screenshots"
RECORDING_DIR = OUTPUT_DIR / "recordings"
LOG_DIR = OUTPUT_DIR / "logs"

for folder in (SCREENSHOT_DIR, RECORDING_DIR, LOG_DIR):
    folder.mkdir(parents=True, exist_ok=True)

CASCADE_DIR = cv2.data.haarcascades
FACE_CASCADE = CASCADE_DIR + "haarcascade_frontalface_default.xml"
FACE_ALTERNATE_CASCADE = CASCADE_DIR + "haarcascade_frontalface_alt2.xml"
EYE_CASCADE = CASCADE_DIR + "haarcascade_eye.xml"
EYE_GLASSES_CASCADE = CASCADE_DIR + "haarcascade_eye_tree_eyeglasses.xml"
SMILE_CASCADE = CASCADE_DIR + "haarcascade_smile.xml"

CAMERA_INDEX = 0
WINDOW_NAME = "Smart Vision | Real-Time Analysis"
FACE_SCALE_FACTOR = 1.1
FACE_MIN_NEIGHBORS = 4
MIN_FACE_SIZE = (40, 40)
EYE_SCALE_FACTOR = 1.1
EYE_MIN_SIZE = (12, 12)
EYE_MIN_NEIGHBORS = 3
SMILE_MIN_NEIGHBORS = 10
SMILE_SCALE_FACTOR = 1.3
SMILE_MIN_SIZE = (20, 15)
