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
    if filters["status"]:
        sessions = sessions.filter(status=filters["status"])
    if filters["start_date"]:
        sessions = sessions.filter(started_at__date__gte=filters["start_date"])
    if filters["end_date"]:
        sessions = sessions.filter(started_at__date__lte=filters["end_date"])
    ordering = filters["order"] or "newest"
    return sessions.order_by(*SESSION_HISTORY_ORDERINGS[ordering])
