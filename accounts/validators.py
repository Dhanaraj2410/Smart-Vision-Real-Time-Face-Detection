from PIL import Image, UnidentifiedImageError
from django.conf import settings
from django.core.exceptions import ValidationError


def validate_profile_image(upload):
    max_size = int(getattr(settings, "MAX_UPLOAD_SIZE", 50 * 1024 * 1024))
    if upload.size > min(max_size, 5 * 1024 * 1024):
        raise ValidationError("Profile images must be no larger than 5 MB.")

    try:
        upload.seek(0)
        with Image.open(upload) as image:
            if image.format not in {"JPEG", "PNG", "WEBP"}:
                raise ValidationError("Use a JPEG, PNG, or WebP profile image.")
            if image.width > 4096 or image.height > 4096:
                raise ValidationError(
                    "Profile images may not exceed 4096 pixels per side."
                )
            image.verify()
        upload.seek(0)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValidationError("Upload a valid image file.") from exc
