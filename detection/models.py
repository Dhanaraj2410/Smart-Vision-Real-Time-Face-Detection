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


class VisitorIdentity(models.Model):
    class MediaRetentionDays(models.IntegerChoices):
        MANUAL = 0, "Manual deletion only"
        THIRTY = 30, "30 days"
        NINETY = 90, "90 days"
        THREE_SIXTY_FIVE = 365, "365 days"

    visitor_id = models.UUIDField(primary_key=True, editable=False)
    media_retention_days = models.PositiveSmallIntegerField(
        choices=MediaRetentionDays.choices,
        default=MediaRetentionDays.MANUAL,
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"Anonymous visitor {self.visitor_id}"


class DetectionSession(models.Model):
    class Mode(models.TextChoices):
        LIVE = "live", "Live Camera"
        IMAGE = "image", "Image Upload"
        VIDEO = "video", "Video Upload"

    class Status(models.TextChoices):
        ACTIVE = "active", "Active"
        COMPLETED = "completed", "Completed"
        FAILED = "failed", "Failed"

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        null=True,
        blank=True,
        related_name="detection_sessions",
    )
    visitor = models.ForeignKey(
        VisitorIdentity,
        on_delete=models.CASCADE,
        null=True,
        blank=True,
        related_name="detection_sessions",
    )
    session_id = models.UUIDField(default=uuid.uuid4, unique=True, editable=False)
    mode = models.CharField(
        max_length=16,
        choices=Mode.choices,
        default=Mode.LIVE,
    )
    model_name = models.CharField(max_length=32, default="yunet")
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
    processing_duration_ms = models.FloatField(
        default=0.0,
        validators=[MinValueValidator(0)],
    )
    settings_snapshot = models.JSONField(default=dict, blank=True)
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
                fields=("visitor", "-started_at"),
                name="session_visitor_started_idx",
            ),
            models.Index(
                fields=("visitor", "mode", "-started_at"),
                name="session_vis_mode_start_idx",
            ),
            models.Index(
                fields=("status", "started_at"),
                name="session_status_started_idx",
            ),
        ]
        constraints = [
            models.CheckConstraint(
                condition=(
                    Q(user__isnull=False, visitor__isnull=True)
                    | Q(user__isnull=True, visitor__isnull=False)
                ),
                name="session_has_one_owner",
            ),
            models.CheckConstraint(
                condition=Q(average_fps__gte=0),
                name="session_average_fps_nonnegative",
            ),
        ]

    def __str__(self):
        owner = self.user or self.visitor
        return f"{owner} · {self.get_mode_display()} · {self.started_at:%Y-%m-%d %H:%M}"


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


class ImageProcessingRecord(models.Model):
    record_id = models.UUIDField(default=uuid.uuid4, unique=True, editable=False)
    visitor = models.ForeignKey(
        VisitorIdentity,
        on_delete=models.CASCADE,
        related_name="image_records",
    )
    session = models.ForeignKey(
        DetectionSession,
        on_delete=models.CASCADE,
        related_name="image_records",
    )
    original_filename = models.CharField(max_length=255)
    image_format = models.CharField(max_length=16)
    width = models.PositiveIntegerField(default=0)
    height = models.PositiveIntegerField(default=0)
    file_size_bytes = models.PositiveBigIntegerField(default=0)
    model_used = models.CharField(max_length=32, default="yunet")
    confidence_threshold = models.FloatField(default=0.45)
    min_face_size = models.PositiveIntegerField(default=16)
    faces_detected = models.PositiveSmallIntegerField(default=0)
    eye_detections = models.PositiveSmallIntegerField(default=0)
    smile_detections = models.PositiveSmallIntegerField(default=0)
    processing_time_ms = models.FloatField(default=0.0)
    quality_metrics = models.JSONField(default=dict, blank=True)
    detections_json = models.JSONField(default=list, blank=True)
    settings_json = models.JSONField(default=dict, blank=True)
    temp_annotated_path = models.CharField(max_length=500, blank=True)
    is_saved = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ("-created_at",)
        indexes = [
            models.Index(
                fields=("visitor", "-created_at"),
                name="imgrec_visitor_created_idx",
            ),
        ]

    def __str__(self):
        return f"Image {self.record_id} · {self.faces_detected} faces"


class VideoProcessingJob(models.Model):
    class Status(models.TextChoices):
        QUEUED = "queued", "Queued"
        PROCESSING = "processing", "Processing"
        PAUSED = "paused", "Paused"
        COMPLETED = "completed", "Completed"
        CANCELLED = "cancelled", "Cancelled"
        FAILED = "failed", "Failed"

    job_id = models.UUIDField(default=uuid.uuid4, unique=True, editable=False)
    visitor = models.ForeignKey(
        VisitorIdentity,
        on_delete=models.CASCADE,
        related_name="video_jobs",
    )
    session = models.ForeignKey(
        DetectionSession,
        on_delete=models.CASCADE,
        related_name="video_jobs",
    )
    original_filename = models.CharField(max_length=255)
    video_format = models.CharField(max_length=16)
    file_size_bytes = models.PositiveBigIntegerField(default=0)
    input_path = models.CharField(max_length=500, blank=True)
    output_path = models.CharField(max_length=500, blank=True)
    status = models.CharField(
        max_length=16,
        choices=Status.choices,
        default=Status.QUEUED,
    )
    progress_percent = models.FloatField(default=0.0)
    current_frame = models.PositiveIntegerField(default=0)
    total_frames = models.PositiveIntegerField(default=0)
    duration_seconds = models.FloatField(default=0.0)
    width = models.PositiveIntegerField(default=0)
    height = models.PositiveIntegerField(default=0)
    source_fps = models.FloatField(default=0.0)
    processed_fps = models.FloatField(default=0.0)
    max_faces = models.PositiveSmallIntegerField(default=0)
    current_face_count = models.PositiveIntegerField(default=0)
    total_face_detections = models.PositiveBigIntegerField(default=0)
    eye_detection_frames = models.PositiveIntegerField(default=0)
    smile_detection_frames = models.PositiveIntegerField(default=0)
    processing_time_seconds = models.FloatField(default=0.0)
    frame_skip = models.PositiveSmallIntegerField(default=1)
    model_used = models.CharField(max_length=32, default="yunet")
    confidence_threshold = models.FloatField(default=0.5)
    min_face_size = models.PositiveIntegerField(default=24)
    settings_json = models.JSONField(default=dict, blank=True)
    celery_task_id = models.CharField(max_length=255, blank=True)
    error_message = models.TextField(blank=True)
    is_saved = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)
    started_at = models.DateTimeField(null=True, blank=True)
    completed_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ("-created_at",)
        indexes = [
            models.Index(
                fields=("visitor", "-created_at"),
                name="vidjob_visitor_created_idx",
            ),
            models.Index(
                fields=("status", "created_at"),
                name="vidjob_status_created_idx",
            ),
        ]

    @property
    def is_terminal(self):
        return self.status in {
            self.Status.COMPLETED,
            self.Status.CANCELLED,
            self.Status.FAILED,
        }

    def __str__(self):
        return f"Video job {self.job_id} ({self.get_status_display()})"


class DetectionResult(models.Model):
    session = models.ForeignKey(
        DetectionSession,
        on_delete=models.CASCADE,
        related_name="detection_results",
    )
    image_record = models.ForeignKey(
        ImageProcessingRecord,
        on_delete=models.CASCADE,
        null=True,
        blank=True,
        related_name="results",
    )
    video_job = models.ForeignKey(
        VideoProcessingJob,
        on_delete=models.CASCADE,
        null=True,
        blank=True,
        related_name="results",
    )
    frame_index = models.PositiveIntegerField(default=0)
    track_id = models.PositiveIntegerField(default=1)
    bbox_x = models.IntegerField(default=0)
    bbox_y = models.IntegerField(default=0)
    bbox_w = models.PositiveIntegerField(default=0)
    bbox_h = models.PositiveIntegerField(default=0)
    confidence = models.FloatField(null=True, blank=True)
    eye_count = models.PositiveSmallIntegerField(default=0)
    smile_count = models.PositiveSmallIntegerField(default=0)
    landmarks_json = models.JSONField(default=list, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ("frame_index", "track_id")
        indexes = [
            models.Index(
                fields=("session", "frame_index"),
                name="detres_session_frame_idx",
            ),
        ]

    def __str__(self):
        return f"Face #{self.track_id} @ frame {self.frame_index}"


class SavedScreenshot(models.Model):
    class SourceMode(models.TextChoices):
        LIVE = "live", "Live Camera"
        IMAGE = "image", "Image Upload"

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        null=True,
        blank=True,
        related_name="saved_screenshots",
    )
    visitor = models.ForeignKey(
        VisitorIdentity,
        on_delete=models.CASCADE,
        null=True,
        blank=True,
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
    source_mode = models.CharField(
        max_length=16,
        choices=SourceMode.choices,
        default=SourceMode.LIVE,
    )
    title = models.CharField(max_length=160, blank=True)
    faces_detected = models.PositiveSmallIntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ("-created_at",)
        indexes = [
            models.Index(
                fields=("user", "-created_at"),
                name="shot_user_created_idx",
            ),
            models.Index(
                fields=("visitor", "-created_at"),
                name="shot_visitor_created_idx",
            ),
        ]
        constraints = [
            models.CheckConstraint(
                condition=(
                    Q(user__isnull=False, visitor__isnull=True)
                    | Q(user__isnull=True, visitor__isnull=False)
                ),
                name="screenshot_has_one_owner",
            )
        ]

    def clean(self):
        super().clean()
        if self.session_id:
            session = self.session
            if self.user_id != session.user_id or self.visitor_id != session.visitor_id:
                raise ValidationError(
                    "A screenshot and its session must have the same owner."
                )

    def __str__(self):
        return f"Screenshot {self.pk} · {self.user or self.visitor}"


class SavedRecording(models.Model):
    class SourceMode(models.TextChoices):
        LIVE = "live", "Live Camera"
        VIDEO = "video", "Video Upload"

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        null=True,
        blank=True,
        related_name="saved_recordings",
    )
    visitor = models.ForeignKey(
        VisitorIdentity,
        on_delete=models.CASCADE,
        null=True,
        blank=True,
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
    source_mode = models.CharField(
        max_length=16,
        choices=SourceMode.choices,
        default=SourceMode.LIVE,
    )
    title = models.CharField(max_length=160, blank=True)
    faces_detected = models.PositiveSmallIntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ("-created_at",)
        indexes = [
            models.Index(
                fields=("user", "-created_at"),
                name="recording_user_created_idx",
            ),
            models.Index(
                fields=("visitor", "-created_at"),
                name="recording_visitor_created_idx",
            ),
        ]
        constraints = [
            models.CheckConstraint(
                condition=(
                    Q(user__isnull=False, visitor__isnull=True)
                    | Q(user__isnull=True, visitor__isnull=False)
                ),
                name="recording_has_one_owner",
            )
        ]

    def clean(self):
        super().clean()
        if self.session_id:
            session = self.session
            if self.user_id != session.user_id or self.visitor_id != session.visitor_id:
                raise ValidationError(
                    "A recording and its session must have the same owner."
                )

    def __str__(self):
        return f"Recording {self.pk} · {self.user or self.visitor}"
