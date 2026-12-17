"""Serialization helpers for downloadable detection data."""

from django.utils import timezone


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
        for record in session.records.all().order_by("timestamp", "pk")
    ]


def session_detection_results(session):
    """Serialize tracked face detections for a session."""
    return [
        {
            "frame_index": result.frame_index,
            "track_id": result.track_id,
            "bbox": {
                "x": result.bbox_x,
                "y": result.bbox_y,
                "width": result.bbox_w,
                "height": result.bbox_h,
            },
            "confidence": result.confidence,
            "eye_count": result.eye_count,
            "smile_count": result.smile_count,
            "landmarks": result.landmarks_json,
        }
        for result in session.detection_results.all().order_by("frame_index", "pk")
    ]


def session_detail(session):
    """Return a complete JSON representation of one detection session."""
    payload = session_summary(session)
    payload["settings"] = session.settings_snapshot
    payload["samples"] = session_records(session)
    payload["detection_results"] = session_detection_results(session)
    return payload


def history_payload(sessions):
    """Build a versioned payload for filtered session history."""
    items = [session_summary(session) for session in sessions.iterator()]
    return {
        "schema_version": 1,
        "exported_at": timezone.now().isoformat(),
        "session_count": len(items),
        "sessions": items,
    }


def session_payload(session):
    """Build a versioned payload for one detection session."""
    return {
        "schema_version": 1,
        "exported_at": timezone.now().isoformat(),
        "session": session_detail(session),
    }
