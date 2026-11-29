import uuid

from django.conf import settings
from django.core.exceptions import ValidationError
from django.core.validators import FileExtensionValidator, MinValueValidator
from django.db import models
from django.db.models import Q

from .validators import (
    recording_upload_to,
    screenshot_upload_to,
    validate_recording,
    validate_screenshot,
)


class DetectionSession(models.Model):
    class Status(models.TextChoices):
        ACTIVE = "active", "Active"
        COMPLETED = "completed", "Completed"
        FAILED = "failed", "Failed"

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="detection_sessions",
    )
    session_id = models.UUIDField(default=uuid.uuid4, unique=True, editable=False)
    started_at = models.DateTimeField(auto_now_add=True)
    ended_at = models.DateTimeField(null=True, blank=True)
    total_frames = models.PositiveIntegerField(default=0)
    max_faces = models.PositiveSmallIntegerField(default=0)
    total_face_detections = models.PositiveBigIntegerField(default=0)
    eye_detection_frames = models.PositiveIntegerField(default=0)
    smile_detection_frames = models.PositiveIntegerField(default=0)
    average_fps = models.FloatField(
        default=0,
        validators=[MinValueValidator(0)],
    )
    status = models.CharField(
        max_length=12,
        choices=Status.choices,
        default=Status.ACTIVE,
    )

    class Meta:
        ordering = ("-started_at",)
        indexes = [
            models.Index(
                fields=("user", "-started_at"),
                name="session_user_started_idx",
            ),
            models.Index(
                fields=("status", "started_at"),
                name="session_status_started_idx",
            ),
        ]
        constraints = [
            models.CheckConstraint(
                condition=Q(average_fps__gte=0),
                name="session_average_fps_nonnegative",
            ),
        ]

    def __str__(self):
        return f"{self.user} · {self.started_at:%Y-%m-%d %H:%M}"


class DetectionRecord(models.Model):
    session = models.ForeignKey(
        DetectionSession,
        on_delete=models.CASCADE,
        related_name="records",
    )
    timestamp = models.DateTimeField(auto_now_add=True)
    face_count = models.PositiveSmallIntegerField(default=0)
    eye_count = models.PositiveSmallIntegerField(default=0)
    smile_count = models.PositiveSmallIntegerField(default=0)

    class Meta:
        ordering = ("timestamp",)
        indexes = [
            models.Index(
                fields=("session", "timestamp"),
                name="record_session_time_idx",
            ),
        ]

    def __str__(self):
        return f"{self.session.session_id} · {self.timestamp:%H:%M:%S}"


class SavedScreenshot(models.Model):
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="saved_screenshots",
    )
    session = models.ForeignKey(
        DetectionSession,
        on_delete=models.CASCADE,
        related_name="screenshots",
    )
    image = models.ImageField(
        upload_to=screenshot_upload_to,
        validators=[
            FileExtensionValidator(["jpg", "jpeg", "png", "webp"]),
            validate_screenshot,
        ],
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ("-created_at",)
        indexes = [
            models.Index(
                fields=("user", "-created_at"),
                name="shot_user_created_idx",
            )
        ]

    def clean(self):
        super().clean()
        if self.session_id and self.user_id != self.session.user_id:
            raise ValidationError(
                "A screenshot and its session must belong to the same user."
            )

    def __str__(self):
        return f"Screenshot {self.pk} · {self.user}"


class SavedRecording(models.Model):
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="saved_recordings",
    )
    session = models.ForeignKey(
        DetectionSession,
        on_delete=models.CASCADE,
        related_name="recordings",
    )
    video = models.FileField(
        upload_to=recording_upload_to,
        validators=[
            FileExtensionValidator(["webm", "mp4"]),
            validate_recording,
        ],
    )
    duration_seconds = models.PositiveIntegerField(
        validators=[MinValueValidator(1)],
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ("-created_at",)
        indexes = [
            models.Index(
                fields=("user", "-created_at"),
                name="recording_user_created_idx",
            )
        ]

    def clean(self):
        super().clean()
        if self.session_id and self.user_id != self.session.user_id:
            raise ValidationError(
                "A recording and its session must belong to the same user."
            )

    def __str__(self):
        return f"Recording {self.pk} · {self.user}"
