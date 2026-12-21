import asyncio
import json
import logging
import threading
import time
import uuid

import cv2
from aiortc import MediaStreamTrack, RTCPeerConnection
from aiortc.contrib.media import MediaRelay
from aiortc.exceptions import InvalidStateError
from av import VideoFrame
from asgiref.sync import sync_to_async
from django.conf import settings
from django.db import DatabaseError, close_old_connections
from django.utils import timezone

from smart_vision import config

from .models import DetectionRecord, DetectionSession
from .processing import VisionFrameProcessor

logger = logging.getLogger(__name__)
active_sessions = {}
pending_sessions = {}
session_capacity_lock = asyncio.Lock()
relay = MediaRelay()


class SessionMetrics:
    def __init__(self):
        self._lock = threading.Lock()
        self.started_at = time.perf_counter()
        self.total_frames = 0
        self.max_faces = 0
        self.total_face_detections = 0
        self.eye_detection_frames = 0
        self.smile_detection_frames = 0
        self.face_count = 0
        self.eye_count = 0
        self.smile_count = 0
        self.average_fps = 0.0
        self.last_processing_ms = 0.0

    def update(self, stats):
        with self._lock:
            self.total_frames += 1
            self.face_count = stats["face_count"]
            self.eye_count = stats["eye_count"]
            self.smile_count = stats["smile_count"]
            self.max_faces = max(self.max_faces, self.face_count)
            self.total_face_detections += self.face_count
            self.eye_detection_frames += int(self.eye_count > 0)
            self.smile_detection_frames += int(self.smile_count > 0)
            self.last_processing_ms = float(stats.get("processing_time_ms", 0.0))
            elapsed = max(time.perf_counter() - self.started_at, 1e-6)
            self.average_fps = self.total_frames / elapsed

    def snapshot(self):
        with self._lock:
            return {
                "total_frames": self.total_frames,
                "max_faces": self.max_faces,
                "total_face_detections": self.total_face_detections,
                "eye_detection_frames": self.eye_detection_frames,
                "smile_detection_frames": self.smile_detection_frames,
                "average_fps": self.average_fps,
                "face_count": self.face_count,
                "eye_count": self.eye_count,
                "smile_count": self.smile_count,
                "processing_time_ms": self.last_processing_ms,
            }


class StreamOptions:
    def __init__(self):
        self.faces_enabled = True
        self.eyes_enabled = True
        self.smiles_enabled = True
        self.privacy_enabled = False
        self.paused = False
        self.landmarks_enabled = False
        self.show_confidence = True
        self.draw_privacy_boxes = False
        self.model_name = settings.DEFAULT_DETECTOR_MODEL
        self.confidence_threshold = config.DEFAULT_CONFIDENCE_THRESHOLD
        self.min_face_size = config.MIN_FACE_SIZE[0]
        self.box_color = "sky"
        self.blur_mode = "pixelate"
        self.data_channel = None
        self.settings_version = 0

    def update(self, payload, processor=None):
        if not isinstance(payload, dict) or payload.get("type") != "settings":
            return False
        for key in (
            "faces_enabled",
            "eyes_enabled",
            "smiles_enabled",
            "privacy_enabled",
            "paused",
            "landmarks_enabled",
            "show_confidence",
            "draw_privacy_boxes",
        ):
            value = payload.get(key)
            if isinstance(value, bool):
                setattr(self, key, value)

        model_name = payload.get("model_name")
        if isinstance(model_name, str) and model_name.lower() in {"yunet", "haar"}:
            self.model_name = model_name.lower()

        confidence = payload.get("confidence_threshold")
        if isinstance(confidence, (int, float)) and not isinstance(confidence, bool):
            self.confidence_threshold = max(0.1, min(0.99, float(confidence)))

        min_face = payload.get("min_face_size")
        if isinstance(min_face, (int, float)) and not isinstance(min_face, bool):
            self.min_face_size = max(8, min(300, int(min_face)))

        box_color = payload.get("box_color")
        if isinstance(box_color, str) and len(box_color) <= 24:
            self.box_color = box_color

        blur_mode = payload.get("blur_mode")
        if blur_mode in {"pixelate", "gaussian"}:
            self.blur_mode = blur_mode

        if processor is not None:
            processor.configure(
                model_name=self.model_name,
                confidence_threshold=self.confidence_threshold,
                min_face_size=self.min_face_size,
                box_color=self.box_color,
                blur_mode=self.blur_mode,
                landmarks_enabled=self.landmarks_enabled,
                show_confidence=self.show_confidence,
                draw_privacy_boxes=self.draw_privacy_boxes,
            )
        self.settings_version += 1
        return True


class ProcessedVideoTrack(MediaStreamTrack):
    kind = "video"

    def __init__(self, source_track, session):
        super().__init__()
        self.source_track = relay.subscribe(source_track)
        self.session = session
        self.last_stats_sent = 0.0
        self.last_record_saved = 0.0
        self.frame_counter = 0
        self.last_rendered = None
        self.last_stats = session.metrics.snapshot()
        self.last_settings_version = getattr(session.options, "settings_version", 0)

    async def recv(self):
        frame = await self.source_track.recv()
        source = frame.to_ndarray(format="bgr24")
        current_version = getattr(self.session.options, "settings_version", 0)

        if self.session.options.paused:
            if self.session.options.privacy_enabled:
                rendered, _ = await asyncio.to_thread(
                    self.session.processor.process,
                    source,
                    True,
                    False,
                    False,
                    True,
                )
            else:
                rendered = source.copy()
            cv2.putText(
                rendered,
                "PAUSED",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 220, 255),
                2,
                cv2.LINE_AA,
            )
            stats = self.session.metrics.snapshot()
            self.last_settings_version = current_version
        elif (
            self.frame_counter == 0
            or self.last_rendered is None
            or current_version != self.last_settings_version
        ):
            rendered, current_stats = await asyncio.to_thread(
                self.session.processor.process,
                source,
                self.session.options.faces_enabled,
                self.session.options.eyes_enabled,
                self.session.options.smiles_enabled,
                self.session.options.privacy_enabled,
            )
            self.session.metrics.update(current_stats)
            stats = self.session.metrics.snapshot()
            self.last_rendered = rendered
            self.last_stats = stats
            self.last_settings_version = current_version
            now = asyncio.get_running_loop().time()
            if now - self.last_record_saved >= 5:
                await self.session.save_record(stats)
                self.last_record_saved = now
        else:
            rendered = self.last_rendered
            stats = self.last_stats

        self.frame_counter = (self.frame_counter + 1) % 2

        self._send_stats(stats)
        output = VideoFrame.from_ndarray(rendered, format="bgr24")
        output.pts = frame.pts
        output.time_base = frame.time_base
        return output

    def _send_stats(self, stats):
        channel = self.session.options.data_channel
        now = asyncio.get_running_loop().time()
        if (
            channel is None
            or channel.readyState != "open"
            or now - self.last_stats_sent < 0.5
        ):
            return
        processor = getattr(self.session, "processor", None)
        model_used = getattr(processor, "active_model", "yunet") if processor else "yunet"
        try:
            channel.send(
                json.dumps(
                    {
                        "type": "stats",
                        "face_count": stats["face_count"],
                        "eye_count": stats["eye_count"],
                        "smile_count": stats["smile_count"],
                        "peak_faces": stats["max_faces"],
                        "frames_processed": stats["total_frames"],
                        "fps": round(stats["average_fps"], 1),
                        "processing_time_ms": round(stats.get("processing_time_ms", 0.0), 1),
                        "model_used": model_used,
                    }
                )
            )
            self.last_stats_sent = now
        except (InvalidStateError, RuntimeError, OSError):
            logger.debug("Skipped live stats send because the data channel closed.")

    def stop(self):
        try:
            self.source_track.stop()
        except Exception:
            pass
        super().stop()


class WebRTCSession:
    def __init__(self, database_id, session_uuid, owner_id, peer, processor):
        self.database_id = database_id
        self.session_uuid = str(session_uuid)
        self.owner_id = owner_id
        self.peer = peer
        self.processor = processor
        self.metrics = SessionMetrics()
        self.options = StreamOptions()
        self.track = None
        self._close_lock = asyncio.Lock()
        self._closed = False

    def add_remote_track(self, track):
        if track.kind != "video":
            logger.info(
                "Ignoring non-video WebRTC track for session %s",
                self.session_uuid,
            )
            return
        if self.track is not None:
            logger.warning(
                "Ignoring extra video track for session %s",
                self.session_uuid,
            )
            track.stop()
            return
        self.track = ProcessedVideoTrack(track, self)
        self.peer.addTrack(self.track)

    async def save_record(self, stats):
        try:
            await sync_to_async(
                save_detection_record,
                thread_sensitive=False,
            )(
                self.database_id,
                stats,
            )
        except DatabaseError:
            logger.exception(
                "Could not save an aggregate detection sample for session %s",
                self.session_uuid,
            )

    async def close(self, status=DetectionSession.Status.COMPLETED):
        async with self._close_lock:
            if self._closed:
                return
            self._closed = True
            active_sessions.pop(self.session_uuid, None)
            final_status = status
            if self.peer.connectionState != "closed":
                try:
                    await self.peer.close()
                except (RuntimeError, OSError):
                    logger.exception(
                        "Could not close the WebRTC peer for session %s",
                        self.session_uuid,
                    )
                    final_status = DetectionSession.Status.FAILED
            stats = self.metrics.snapshot()
            try:
                await sync_to_async(
                    finalize_session,
                    thread_sensitive=False,
                )(
                    self.database_id,
                    stats,
                    final_status,
                    getattr(self.processor, "active_model", "yunet"),
                )
            except DatabaseError:
                logger.exception(
                    "Could not finalize database metrics for session %s",
                    self.session_uuid,
                )


async def reserve_session_slot(owner_id):
    async with session_capacity_lock:
        active_for_user = sum(
            session.owner_id == owner_id
            for session in active_sessions.values()
        )
        pending_for_user = sum(
            pending_owner == owner_id for pending_owner in pending_sessions.values()
        )
        if (
            len(active_sessions) + len(pending_sessions)
            >= settings.WEBRTC_MAX_SESSIONS
            or active_for_user + pending_for_user
            >= settings.WEBRTC_MAX_SESSIONS_PER_VISITOR
        ):
            return None
        reservation = str(uuid.uuid4())
        pending_sessions[reservation] = owner_id
        return reservation


def release_session_reservation(reservation):
    pending_sessions.pop(reservation, None)


def activate_session(reservation, session):
    release_session_reservation(reservation)
    active_sessions[session.session_uuid] = session


def finalize_session(database_id, stats, status, model_name=None):
    close_old_connections()
    try:
        updates = {
            "ended_at": timezone.now(),
            "total_frames": stats["total_frames"],
            "max_faces": stats["max_faces"],
            "total_face_detections": stats["total_face_detections"],
            "eye_detection_frames": stats["eye_detection_frames"],
            "smile_detection_frames": stats["smile_detection_frames"],
            "average_fps": stats["average_fps"],
            "status": status,
        }
        if model_name:
            updates["model_name"] = model_name
        DetectionSession.objects.filter(
            pk=database_id,
            status=DetectionSession.Status.ACTIVE,
        ).update(**updates)
    finally:
        close_old_connections()


def save_detection_record(database_id, stats):
    close_old_connections()
    try:
        DetectionRecord.objects.create(
            session_id=database_id,
            face_count=stats["face_count"],
            eye_count=stats["eye_count"],
            smile_count=stats["smile_count"],
        )
    finally:
        close_old_connections()
