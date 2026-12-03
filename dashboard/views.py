from django.db.models import Avg, Count, Max, Sum
from django.db.models.functions import TruncDate
from django.shortcuts import render

from .forms import SessionComparisonForm
from detection.forms import SessionHistoryFilterForm
from detection.models import (
    DetectionRecord,
    DetectionSession,
    ImageProcessingRecord,
    SavedRecording,
    SavedScreenshot,
    VideoProcessingJob,
)
from detection.querysets import filtered_history_queryset


def landing(request):
    return render(request, "dashboard/landing.html")


def home(request):
    filter_form = SessionHistoryFilterForm(request.GET)
    if not filter_form.is_valid():
        response = render(
            request,
            "dashboard/home.html",
            {
                "filter_form": filter_form,
                "sessions": (),
                "chart_data": [],
                "mode_chart_data": [],
                "session_count": 0,
                "image_count": 0,
                "video_count": 0,
                "total_faces": 0,
                "average_fps": 0,
                "avg_processing_ms": 0,
                "screenshot_count": 0,
                "recording_count": 0,
            },
        )
        response.status_code = 400
        return response

    sessions = filtered_history_queryset(
        request.visitor_id,
        filter_form.cleaned_data,
    )
    comparison_form = SessionComparisonForm(
        request.GET if "compare" in request.GET else None,
        session_queryset=sessions,
        require_comparison="compare" in request.GET,
    )
    comparison_sessions = None
    comparison_deltas = None
    if comparison_form.is_valid():
        first_session = comparison_form.cleaned_data["first_session"]
        second_session = comparison_form.cleaned_data["second_session"]
        if first_session and second_session:
            comparison_sessions = (first_session, second_session)
            comparison_deltas = {
                "total_frames": second_session.total_frames - first_session.total_frames,
                "total_face_detections": (
                    second_session.total_face_detections
                    - first_session.total_face_detections
                ),
                "max_faces": second_session.max_faces - first_session.max_faces,
                "average_fps": (
                    second_session.average_fps - first_session.average_fps
                ),
                "eye_detection_frames": (
                    second_session.eye_detection_frames
                    - first_session.eye_detection_frames
                ),
                "smile_detection_frames": (
                    second_session.smile_detection_frames
                    - first_session.smile_detection_frames
                ),
            }

    totals = sessions.aggregate(
        session_count=Count("pk"),
        total_faces=Sum("total_face_detections"),
        max_faces=Max("max_faces"),
        average_fps=Avg("average_fps"),
        avg_processing_ms=Avg("processing_duration_ms"),
        eye_frames=Sum("eye_detection_frames"),
        smile_frames=Sum("smile_detection_frames"),
    )

    image_qs = ImageProcessingRecord.objects.filter(visitor_id=request.visitor_id)
    video_qs = VideoProcessingJob.objects.filter(
        visitor_id=request.visitor_id,
        status=VideoProcessingJob.Status.COMPLETED,
    )
    start_date = filter_form.cleaned_data["start_date"]
    end_date = filter_form.cleaned_data["end_date"]
    if start_date:
        image_qs = image_qs.filter(created_at__date__gte=start_date)
        video_qs = video_qs.filter(created_at__date__gte=start_date)
    if end_date:
        image_qs = image_qs.filter(created_at__date__lte=end_date)
        video_qs = video_qs.filter(created_at__date__lte=end_date)

    samples = DetectionRecord.objects.filter(
        session__visitor_id=request.visitor_id,
        session__user__isnull=True,
    )
    if start_date:
        samples = samples.filter(timestamp__date__gte=start_date)
    if end_date:
        samples = samples.filter(timestamp__date__lte=end_date)
    chart_data = [
        {
            "date": row["day"].isoformat(),
            "faces": row["faces"],
            "eyes": row["eyes"],
            "smiles": row["smiles"],
        }
        for row in samples.annotate(day=TruncDate("timestamp"))
        .values("day")
        .annotate(
            faces=Sum("face_count"),
            eyes=Sum("eye_count"),
            smiles=Sum("smile_count"),
        )
        .order_by("day")
    ]

    mode_counts = {
        row["mode"]: row["count"]
        for row in sessions.values("mode").annotate(count=Count("pk"))
    }
    mode_chart_data = [
        {"label": "Live Camera", "count": mode_counts.get(DetectionSession.Mode.LIVE, 0)},
        {"label": "Image Upload", "count": mode_counts.get(DetectionSession.Mode.IMAGE, 0)},
        {"label": "Video Upload", "count": mode_counts.get(DetectionSession.Mode.VIDEO, 0)},
    ]

    screenshots = SavedScreenshot.objects.filter(
        visitor_id=request.visitor_id,
        user__isnull=True,
    ).select_related("session")
    recordings = SavedRecording.objects.filter(
        visitor_id=request.visitor_id,
        user__isnull=True,
    ).select_related("session")
    return render(
        request,
        "dashboard/home.html",
        {
            "filter_form": filter_form,
            "sessions": sessions[:10],
            "session_count": totals["session_count"],
            "image_count": image_qs.count(),
            "video_count": video_qs.count(),
            "total_faces": totals["total_faces"] or 0,
            "max_faces": totals["max_faces"] or 0,
            "average_fps": totals["average_fps"] or 0,
            "avg_processing_ms": totals["avg_processing_ms"] or 0,
            "eye_frames": totals["eye_frames"] or 0,
            "smile_frames": totals["smile_frames"] or 0,
            "screenshot_count": screenshots.count(),
            "recording_count": recordings.count(),
            "chart_data": chart_data,
            "mode_chart_data": mode_chart_data,
            "recent_screenshots": screenshots[:4],
            "recent_recordings": recordings[:4],
            "comparison_form": comparison_form,
            "comparison_sessions": comparison_sessions,
            "comparison_deltas": comparison_deltas,
        },
    )


def about(request):
    return render(request, "dashboard/about.html")


def server_error(request):
    return render(request, "errors/500.html", status=500)
