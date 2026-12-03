from django.contrib import admin

from .models import (
    DetectionRecord,
    DetectionResult,
    DetectionSession,
    ImageProcessingRecord,
    SavedRecording,
    SavedScreenshot,
    VideoProcessingJob,
    VisitorIdentity,
)


class DetectionRecordInline(admin.TabularInline):
    model = DetectionRecord
    extra = 0
    readonly_fields = ("timestamp", "face_count", "eye_count", "smile_count")
    can_delete = False


@admin.register(DetectionSession)
class DetectionSessionAdmin(admin.ModelAdmin):
    list_display = (
        "session_id",
        "mode",
        "model_name",
        "user",
        "visitor",
        "started_at",
        "status",
        "total_frames",
        "max_faces",
        "average_fps",
    )
    list_filter = ("mode", "status", "model_name", "started_at")
    date_hierarchy = "started_at"
    search_fields = (
        "session_id",
        "user__username",
        "user__email",
        "visitor__visitor_id__exact",
    )
    readonly_fields = (
        "session_id",
        "started_at",
        "ended_at",
        "total_frames",
        "max_faces",
        "total_face_detections",
        "eye_detection_frames",
        "smile_detection_frames",
        "average_fps",
        "processing_duration_ms",
    )
    inlines = (DetectionRecordInline,)


@admin.register(VisitorIdentity)
class VisitorIdentityAdmin(admin.ModelAdmin):
    list_display = ("visitor_id", "media_retention_days", "created_at")
    list_filter = ("media_retention_days", "created_at")
    search_fields = ("visitor_id__exact",)
    readonly_fields = ("visitor_id", "created_at", "updated_at")


@admin.register(DetectionRecord)
class DetectionRecordAdmin(admin.ModelAdmin):
    list_display = (
        "session",
        "timestamp",
        "face_count",
        "eye_count",
        "smile_count",
    )
    list_filter = ("timestamp",)
    date_hierarchy = "timestamp"
    search_fields = (
        "session__session_id",
        "session__user__username",
        "session__visitor__visitor_id__exact",
    )


@admin.register(ImageProcessingRecord)
class ImageProcessingRecordAdmin(admin.ModelAdmin):
    list_display = (
        "record_id",
        "original_filename",
        "image_format",
        "faces_detected",
        "model_used",
        "processing_time_ms",
        "is_saved",
        "created_at",
    )
    list_filter = ("image_format", "model_used", "is_saved", "created_at")
    search_fields = ("record_id", "original_filename", "visitor__visitor_id__exact")
    readonly_fields = ("record_id", "created_at")


@admin.register(VideoProcessingJob)
class VideoProcessingJobAdmin(admin.ModelAdmin):
    list_display = (
        "job_id",
        "original_filename",
        "status",
        "progress_percent",
        "max_faces",
        "total_face_detections",
        "model_used",
        "is_saved",
        "created_at",
    )
    list_filter = ("status", "video_format", "model_used", "is_saved", "created_at")
    search_fields = ("job_id", "original_filename", "visitor__visitor_id__exact")
    readonly_fields = ("job_id", "created_at", "started_at", "completed_at")


@admin.register(DetectionResult)
class DetectionResultAdmin(admin.ModelAdmin):
    list_display = (
        "session",
        "frame_index",
        "track_id",
        "confidence",
        "eye_count",
        "smile_count",
        "created_at",
    )
    list_filter = ("created_at",)
    search_fields = ("session__session_id",)


@admin.register(SavedScreenshot)
class SavedScreenshotAdmin(admin.ModelAdmin):
    list_display = (
        "id",
        "source_mode",
        "faces_detected",
        "user",
        "visitor",
        "session",
        "created_at",
    )
    list_filter = ("source_mode", "created_at")
    date_hierarchy = "created_at"
    search_fields = (
        "title",
        "user__username",
        "visitor__visitor_id__exact",
        "session__session_id",
    )
    readonly_fields = ("created_at",)


@admin.register(SavedRecording)
class SavedRecordingAdmin(admin.ModelAdmin):
    list_display = (
        "id",
        "source_mode",
        "faces_detected",
        "user",
        "visitor",
        "session",
        "duration_seconds",
        "created_at",
    )
    list_filter = ("source_mode", "created_at")
    date_hierarchy = "created_at"
    search_fields = (
        "title",
        "user__username",
        "visitor__visitor_id__exact",
        "session__session_id",
    )
    readonly_fields = ("created_at",)
