import asyncio
import json
import logging
import threading
import time
import uuid

import cv2
from aiortc import MediaStreamTrack, RTCPeerConnection
from aiortc.contrib.media import MediaRelay
from av import VideoFrame
from asgiref.sync import sync_to_async
from django.conf import settings
from django.db import DatabaseError, close_old_connections
from django.utils import timezone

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
            }


class StreamOptions:
    def __init__(self):
        self.faces_enabled = True
        self.eyes_enabled = True
        self.smiles_enabled = True
        self.privacy_enabled = False
        self.paused = False
        self.data_channel = None

    def update(self, payload):
        if not isinstance(payload, dict) or payload.get("type") != "settings":
            return False
        for key in (
            "faces_enabled",
            "eyes_enabled",
            "smiles_enabled",
            "privacy_enabled",
            "paused",
        ):
            value = payload.get(key)
            if isinstance(value, bool):
                setattr(self, key, value)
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

    async def recv(self):
        frame = await self.source_track.recv()
        source = frame.to_ndarray(format="bgr24")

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
        elif self.frame_counter == 0 or self.last_rendered is None:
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
                }
            )
        )
        self.last_stats_sent = now

    def stop(self):
        self.source_track.stop()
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
                )(self.database_id, stats, final_status)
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


def finalize_session(database_id, stats, status):
    close_old_connections()
    try:
        DetectionSession.objects.filter(
            pk=database_id,
            status=DetectionSession.Status.ACTIVE,
        ).update(
            ended_at=timezone.now(),
            total_frames=stats["total_frames"],
            max_faces=stats["max_faces"],
            total_face_detections=stats["total_face_detections"],
            eye_detection_frames=stats["eye_detection_frames"],
            smile_detection_frames=stats["smile_detection_frames"],
            average_fps=stats["average_fps"],
            status=status,
        )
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
