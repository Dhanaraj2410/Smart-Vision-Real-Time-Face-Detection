from django.db.models import Avg, Count, Max, Sum
from django.db.models.functions import TruncDate
from django.shortcuts import render
from django.utils.dateparse import parse_date

from detection.models import DetectionRecord, DetectionSession


def home(request):
    if not request.user.is_authenticated:
        return render(request, "dashboard/landing.html")

    sessions = DetectionSession.objects.filter(user=request.user)
    date_from = parse_date(request.GET.get("from", ""))
    date_to = parse_date(request.GET.get("to", ""))
    if date_from:
        sessions = sessions.filter(started_at__date__gte=date_from)
    if date_to:
        sessions = sessions.filter(started_at__date__lte=date_to)

    totals = sessions.aggregate(
        session_count=Count("id"),
        total_faces=Sum("total_face_detections"),
        max_faces=Max("max_faces"),
        average_fps=Avg("average_fps"),
        eye_frames=Sum("eye_detection_frames"),
        smile_frames=Sum("smile_detection_frames"),
    )
    samples = DetectionRecord.objects.filter(session__user=request.user)
    if date_from:
        samples = samples.filter(timestamp__date__gte=date_from)
    if date_to:
        samples = samples.filter(timestamp__date__lte=date_to)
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
    return render(
        request,
        "dashboard/home.html",
        {
            "sessions": sessions[:8],
            "date_from": date_from,
            "date_to": date_to,
            "session_count": totals["session_count"],
            "total_faces": totals["total_faces"],
            "max_faces": totals["max_faces"],
            "average_fps": totals["average_fps"],
            "eye_frames": totals["eye_frames"],
            "smile_frames": totals["smile_frames"],
            "chart_data": chart_data,
            "recent_screenshots": request.user.saved_screenshots.select_related(
                "session"
            )[:4],
            "recent_recordings": request.user.saved_recordings.select_related(
                "session"
            )[:4],
        },
    )
