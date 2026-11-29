from django.conf import settings
from django.core.validators import FileExtensionValidator
from django.db import models

from .validators import validate_profile_image


class UserProfile(models.Model):
    class MediaRetentionDays(models.IntegerChoices):
        MANUAL = 0, "Manual deletion only"
        THIRTY = 30, "30 days"
        NINETY = 90, "90 days"
        THREE_SIXTY_FIVE = 365, "365 days"

    user = models.OneToOneField(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="profile",
    )
    profile_image = models.ImageField(
        upload_to="profiles/",
        blank=True,
        validators=[
            FileExtensionValidator(["jpg", "jpeg", "png", "webp"]),
            validate_profile_image,
        ],
    )
    media_retention_days = models.PositiveSmallIntegerField(
        choices=MediaRetentionDays.choices,
        default=MediaRetentionDays.MANUAL,
        help_text=(
            "Automatic cleanup removes old screenshots and recordings only. "
            "Session analytics are retained."
        ),
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"Profile for {self.user.get_username()}"
