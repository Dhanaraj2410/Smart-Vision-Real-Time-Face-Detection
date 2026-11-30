import cv2
from . import config


class VisionDetector:
    """Detect faces and optional eye and smile patterns in webcam frames."""

    def __init__(self):
        self.face = cv2.CascadeClassifier(config.FACE_CASCADE)
        self.alternate_face = cv2.CascadeClassifier(config.FACE_ALTERNATE_CASCADE)
        self.eye = cv2.CascadeClassifier(config.EYE_CASCADE)
        self.eye_with_glasses = cv2.CascadeClassifier(config.EYE_GLASSES_CASCADE)
        self.smile = cv2.CascadeClassifier(config.SMILE_CASCADE)
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        if (
            self.face.empty()
            or self.alternate_face.empty()
            or self.eye.empty()
            or self.eye_with_glasses.empty()
            or self.smile.empty()
        ):
            raise RuntimeError(
                "Could not load one or more Haar Cascade files. "
                "Reinstall opencv-python or check your OpenCV installation."
            )

    def analyze(self, frame, detect_eyes=True, detect_smiles=True):
        """Return face boxes and feature boxes relative to each face."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = self.clahe.apply(gray)

        faces = self.face.detectMultiScale(
            gray,
            scaleFactor=config.FACE_SCALE_FACTOR,
            minNeighbors=config.FACE_MIN_NEIGHBORS,
            minSize=config.MIN_FACE_SIZE,
        )
        if not len(faces):
            faces = self.alternate_face.detectMultiScale(
                gray,
                scaleFactor=config.FACE_SCALE_FACTOR,
                minNeighbors=config.FACE_MIN_NEIGHBORS,
                minSize=config.MIN_FACE_SIZE,
            )

        results = []
        for (x, y, w, h) in faces:
            face_gray = gray[y:y + h, x:x + w]
            eyes = []
            smiles = []

            if detect_eyes:
                for eye_cascade in (self.eye, self.eye_with_glasses):
                    eyes = eye_cascade.detectMultiScale(
                        face_gray,
                        scaleFactor=config.EYE_SCALE_FACTOR,
                        minNeighbors=config.EYE_MIN_NEIGHBORS,
                        minSize=config.EYE_MIN_SIZE,
                    )
                    if len(eyes):
                        break

            if detect_smiles:
                # Search mostly in the lower part of the face to reduce false positives.
                lower_face = face_gray[int(h * 0.45):h, :]
                if lower_face.size:
                    smiles = self.smile.detectMultiScale(
                        lower_face,
                        scaleFactor=config.SMILE_SCALE_FACTOR,
                        minNeighbors=config.SMILE_MIN_NEIGHBORS,
                        minSize=config.SMILE_MIN_SIZE,
                    )

            results.append({
                "box": (int(x), int(y), int(w), int(h)),
                "eyes": list(eyes),
                "smiles": list(smiles),
            })
        return results
