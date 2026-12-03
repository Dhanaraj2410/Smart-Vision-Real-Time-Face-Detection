from django.db.models import Q

from .models import DetectionSession

SESSION_HISTORY_ORDERINGS = {
    "newest": ("-started_at", "-pk"),
    "oldest": ("started_at", "pk"),
    "faces": ("-total_face_detections", "-started_at", "-pk"),
    "fps": ("-average_fps", "-started_at", "-pk"),
}


def visitor_sessions(visitor_id):
    return DetectionSession.objects.filter(
        visitor_id=visitor_id,
        user__isnull=True,
    )


def filtered_history_queryset(visitor_id, filters):
    sessions = visitor_sessions(visitor_id)
    if filters.get("mode"):
        sessions = sessions.filter(mode=filters["mode"])
    if filters.get("status"):
        sessions = sessions.filter(status=filters["status"])
    if filters.get("start_date"):
        sessions = sessions.filter(started_at__date__gte=filters["start_date"])
    if filters.get("end_date"):
        sessions = sessions.filter(started_at__date__lte=filters["end_date"])
    if filters.get("q"):
        query = filters["q"].strip()
        sessions = sessions.filter(
            Q(model_name__icontains=query) | Q(session_id__icontains=query)
        )
    ordering = filters.get("order") or "newest"
    return sessions.order_by(*SESSION_HISTORY_ORDERINGS[ordering])
