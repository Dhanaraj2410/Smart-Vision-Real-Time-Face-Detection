from pathlib import Path
import uuid

from PIL import Image, UnidentifiedImageError
from django.conf import settings
from django.core.exceptions import ValidationError

MAX_SCREENSHOT_PIXELS = 25_000_000


def validate_screenshot(upload):
    max_size = min(settings.MAX_UPLOAD_SIZE, 15 * 1024 * 1024)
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
