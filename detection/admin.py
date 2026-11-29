from django.contrib import admin

from .models import (
    DetectionRecord,
    DetectionSession,
    SavedRecording,
    SavedScreenshot,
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
        "user",
        "started_at",
        "status",
        "total_frames",
        "max_faces",
        "average_fps",
    )
    list_filter = ("status", "started_at")
    date_hierarchy = "started_at"
    search_fields = ("session_id", "user__username", "user__email")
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
    )
    inlines = (DetectionRecordInline,)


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
    search_fields = ("session__session_id", "session__user__username")


@admin.register(SavedScreenshot)
class SavedScreenshotAdmin(admin.ModelAdmin):
    list_display = ("id", "user", "session", "created_at")
    list_filter = ("created_at",)
    date_hierarchy = "created_at"
    search_fields = ("user__username", "session__session_id")
    readonly_fields = ("created_at",)


@admin.register(SavedRecording)
class SavedRecordingAdmin(admin.ModelAdmin):
    list_display = ("id", "user", "session", "duration_seconds", "created_at")
    list_filter = ("created_at",)
    date_hierarchy = "created_at"
    search_fields = ("user__username", "session__session_id")
    readonly_fields = ("created_at",)
