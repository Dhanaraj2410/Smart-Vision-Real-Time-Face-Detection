from django.contrib import admin

from .models import (
    DetectionRecord,
    DetectionSession,
    SavedRecording,
    SavedScreenshot,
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
        "user",
        "visitor",
        "started_at",
        "status",
        "total_frames",
        "max_faces",
        "average_fps",
    )
    list_filter = ("status", "started_at")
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


@admin.register(SavedScreenshot)
class SavedScreenshotAdmin(admin.ModelAdmin):
    list_display = ("id", "user", "visitor", "session", "created_at")
    list_filter = ("created_at",)
    date_hierarchy = "created_at"
    search_fields = (
        "user__username",
        "visitor__visitor_id__exact",
        "session__session_id",
    )
    readonly_fields = ("created_at",)


@admin.register(SavedRecording)
class SavedRecordingAdmin(admin.ModelAdmin):
    list_display = (
        "id",
        "user",
        "visitor",
        "session",
        "duration_seconds",
        "created_at",
    )
    list_filter = ("created_at",)
    date_hierarchy = "created_at"
    search_fields = (
        "user__username",
        "visitor__visitor_id__exact",
        "session__session_id",
    )
    readonly_fields = ("created_at",)
