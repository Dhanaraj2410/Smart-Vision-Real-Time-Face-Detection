from pathlib import Path
import uuid

import av
import cv2
from PIL import Image, UnidentifiedImageError
from django.conf import settings
from django.core.exceptions import ValidationError

MAX_SCREENSHOT_PIXELS = 25_000_000
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".webm"}


def validate_screenshot(upload):
    max_size = min(settings.MAX_UPLOAD_SIZE, settings.MAX_IMAGE_UPLOAD_SIZE)
    if upload.size > max_size:
        raise ValidationError("Screenshots must be no larger than 15 MB.")

    try:
        upload.seek(0)
        with Image.open(upload) as image:
            if image.format not in {"JPEG", "PNG", "WEBP"}:
                raise ValidationError("Use a JPEG, PNG, or WebP screenshot.")
            if (
                image.width > 8192
                or image.height > 8192
                or image.width * image.height > MAX_SCREENSHOT_PIXELS
            ):
                raise ValidationError("Screenshot dimensions are too large.")
            image.verify()
        upload.seek(0)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValidationError("Upload a valid image file.") from exc


def validate_image_upload(upload):
    """Validate uploaded image extension, size, dimensions, and decoded format."""
    if upload.size > settings.MAX_IMAGE_UPLOAD_SIZE:
        max_mb = round(settings.MAX_IMAGE_UPLOAD_SIZE / (1024 * 1024), 1)
        raise ValidationError(f"Images must be no larger than {max_mb:g} MB.")

    suffix = Path(getattr(upload, "name", "")).suffix.lower()
    if suffix not in ALLOWED_IMAGE_EXTENSIONS:
        raise ValidationError("Allowed image formats: JPG, JPEG, PNG, and WEBP.")

    try:
        upload.seek(0)
        with Image.open(upload) as image:
            if image.format not in {"JPEG", "PNG", "WEBP"}:
                raise ValidationError("File content is not a valid JPG, PNG, or WEBP image.")
            if (
                image.width < 16
                or image.height < 16
                or image.width > 8192
                or image.height > 8192
                or image.width * image.height > MAX_SCREENSHOT_PIXELS
            ):
                raise ValidationError(
                    "Image dimensions must be between 16x16 and 8192x8192 pixels."
                )
            metadata = {
                "format": image.format,
                "width": int(image.width),
                "height": int(image.height),
            }
            image.verify()
        upload.seek(0)
        return metadata
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValidationError("Upload a valid, uncorrupted image file.") from exc


def validate_recording(upload):
    if upload.size > settings.MAX_UPLOAD_SIZE:
        raise ValidationError("The recording exceeds the configured upload limit.")

    suffix = Path(upload.name).suffix.lower()
    upload.seek(0)
    header = upload.read(32)
    upload.seek(0)
    if suffix == ".webm":
        valid = header.startswith(b"\x1a\x45\xdf\xa3")
    elif suffix == ".mp4":
        valid = len(header) >= 8 and header[4:8] == b"ftyp"
    else:
        valid = False
    if not valid:
        raise ValidationError("Upload a valid WebM or MP4 video.")


def validate_video_header(upload):
    """Validate uploaded video size, extension, and container magic bytes."""
    if upload.size > settings.MAX_VIDEO_UPLOAD_SIZE:
        max_mb = round(settings.MAX_VIDEO_UPLOAD_SIZE / (1024 * 1024), 1)
        raise ValidationError(f"Videos must be no larger than {max_mb:g} MB.")

    suffix = Path(getattr(upload, "name", "")).suffix.lower()
    if suffix not in ALLOWED_VIDEO_EXTENSIONS:
        raise ValidationError("Allowed video formats: MP4, AVI, MOV, and WEBM.")

    upload.seek(0)
    header = upload.read(32)
    upload.seek(0)
    if suffix == ".webm":
        valid = header.startswith(b"\x1a\x45\xdf\xa3")
    elif suffix in {".mp4", ".mov"}:
        valid = len(header) >= 8 and header[4:8] in {
            b"ftyp",
            b"moov",
            b"mdat",
            b"wide",
            b"free",
            b"skip",
        }
    elif suffix == ".avi":
        valid = len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"AVI "
    else:
        valid = False

    if not valid:
        raise ValidationError(
            "File signature does not match a valid MP4, AVI, MOV, or WEBM video."
        )
    return suffix.lstrip(".")


def probe_video_metadata(video_path):
    """Extract duration, resolution, FPS, and frame count safely without loading video to RAM."""
    path_str = str(video_path)
    width = 0
    height = 0
    fps = 0.0
    total_frames = 0
    duration_seconds = 0.0

    try:
        with av.open(path_str) as container:
            video_streams = [s for s in container.streams if s.type == "video"]
            if not video_streams:
                raise ValidationError("Uploaded file does not contain a video stream.")
            stream = video_streams[0]
            width = int(stream.width or 0)
            height = int(stream.height or 0)
            if stream.average_rate:
                fps = float(stream.average_rate)
            elif stream.base_rate:
                fps = float(stream.base_rate)
            total_frames = int(stream.frames or 0)
            if container.duration:
                duration_seconds = float(container.duration) / 1_000_000.0
            elif stream.duration and stream.time_base:
                duration_seconds = float(stream.duration * stream.time_base)
    except av.error.FFmpegError as exc:
        raise ValidationError("Uploaded video could not be decoded.") from exc

    if width < 16 or height < 16 or total_frames == 0 or fps <= 0:
        cap = cv2.VideoCapture(path_str)
        if not cap.isOpened():
            cap.release()
            raise ValidationError("Uploaded video could not be opened for processing.")
        try:
            width = width or int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = height or int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            fps = fps or float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            total_frames = total_frames or int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            ok, first_frame = cap.read()
            if not ok or first_frame is None:
                raise ValidationError("Uploaded video contains no readable frames.")
            if not width or not height:
                height, width = first_frame.shape[:2]
        finally:
            cap.release()

    if fps <= 0 or fps > 240:
        fps = 24.0
    if duration_seconds <= 0 and total_frames > 0:
        duration_seconds = total_frames / fps
    if total_frames <= 0 and duration_seconds > 0:
        total_frames = max(1, int(round(duration_seconds * fps)))

    if duration_seconds > settings.MAX_VIDEO_DURATION_SECONDS:
        raise ValidationError(
            f"Video duration ({duration_seconds:.1f}s) exceeds the "
            f"{settings.MAX_VIDEO_DURATION_SECONDS}s limit."
        )
    if total_frames > settings.MAX_VIDEO_FRAMES:
        raise ValidationError(
            f"Video frame count ({total_frames}) exceeds the "
            f"{settings.MAX_VIDEO_FRAMES} frame limit."
        )

    return {
        "width": int(width),
        "height": int(height),
        "fps": round(float(fps), 2),
        "total_frames": int(total_frames),
        "duration_seconds": round(float(duration_seconds), 2),
    }


def screenshot_upload_to(instance, filename):
    suffix = Path(filename).suffix.lower()
    owner = (
        f"users/{instance.user_id}"
        if instance.user_id
        else f"visitors/{instance.visitor_id}"
    )
    return f"screenshots/{owner}/{uuid.uuid4().hex}{suffix}"


def recording_upload_to(instance, filename):
    suffix = Path(filename).suffix.lower()
    owner = (
        f"users/{instance.user_id}"
        if instance.user_id
        else f"visitors/{instance.visitor_id}"
    )
    return f"recordings/{owner}/{uuid.uuid4().hex}{suffix}"
