"""Serialization helpers for downloadable detection data."""


def session_summary(session):
    """Return the stable summary fields shared by JSON exports."""
    return {
        "session_id": str(session.session_id),
        "mode": session.mode,
        "mode_label": session.get_mode_display(),
        "model_name": session.model_name,
        "started_at": session.started_at.isoformat(),
        "ended_at": session.ended_at.isoformat() if session.ended_at else None,
        "status": session.status,
        "status_label": session.get_status_display(),
        "metrics": {
            "total_frames": session.total_frames,
            "total_face_detections": session.total_face_detections,
            "max_faces": session.max_faces,
            "eye_detection_frames": session.eye_detection_frames,
            "smile_detection_frames": session.smile_detection_frames,
            "average_fps": session.average_fps,
        },
    }


def session_records(session):
    """Serialize aggregate detection samples for a session."""
    return [
        {
            "timestamp": record.timestamp.isoformat(),
            "face_count": record.face_count,
            "eye_count": record.eye_count,
            "smile_count": record.smile_count,
        }
        for record in session.records.all()
    ]
