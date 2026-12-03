from fractions import Fraction
import logging
from pathlib import Path
import time

import av
import cv2
from django.conf import settings
from django.db import close_old_connections
from django.utils import timezone

from .models import (
    DetectionRecord,
    DetectionResult,
    DetectionSession,
    VideoProcessingJob,
)
from .processing import VisionFrameProcessor

logger = logging.getLogger(__name__)
PAUSE_MAX_WAIT_SECONDS = 1800
MAX_RESULT_ROWS_PER_JOB = 1000


class StreamingVideoWriter:
    """Stream annotated BGR frames to browser-playable H.264 MP4 via PyAV."""

    def __init__(self, output_path, width, height, fps):
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        # Ensure even dimensions for yuv420p.
        self.width = max(2, int(width) - (int(width) % 2))
        self.height = max(2, int(height) - (int(height) % 2))
        self.fps = max(1, min(60, int(round(fps or 24))))
        self._container = None
        self._stream = None
        self._cv_writer = None
        self._pts = 0
        self._open_writer()

    def _open_writer(self):
        try:
            self._container = av.open(
                str(self.output_path),
                mode="w",
                options={"movflags": "faststart"},
            )
            self._stream = self._container.add_stream("libx264", rate=self.fps)
            self._stream.width = self.width
            self._stream.height = self.height
            self._stream.pix_fmt = "yuv420p"
            self._stream.options = {"preset": "veryfast", "crf": "23"}
            return
        except (av.error.FFmpegError, RuntimeError, ValueError) as exc:
            logger.warning("PyAV libx264 writer unavailable (%s); using OpenCV mp4v.", exc)
            if self._container is not None:
                try:
                    self._container.close()
                except Exception:
                    pass
                self._container = None
                self._stream = None

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._cv_writer = cv2.VideoWriter(
            str(self.output_path),
            fourcc,
            float(self.fps),
            (self.width, self.height),
        )
        if not self._cv_writer.isOpened():
            self._cv_writer.release()
            raise RuntimeError("Could not initialize output video writer.")

    def write(self, bgr_frame):
        if bgr_frame.shape[1] != self.width or bgr_frame.shape[0] != self.height:
            bgr_frame = cv2.resize(
                bgr_frame,
                (self.width, self.height),
                interpolation=cv2.INTER_AREA,
            )
        if self._container is not None and self._stream is not None:
            video_frame = av.VideoFrame.from_ndarray(bgr_frame, format="bgr24")
            video_frame.pts = self._pts
            video_frame.time_base = Fraction(1, self.fps)
            self._pts += 1
            for packet in self._stream.encode(video_frame):
                self._container.mux(packet)
        elif self._cv_writer is not None:
            self._cv_writer.write(bgr_frame)

    def close(self):
        if self._container is not None and self._stream is not None:
            try:
                for packet in self._stream.encode():
                    self._container.mux(packet)
            finally:
                self._container.close()
                self._container = None
                self._stream = None
        if self._cv_writer is not None:
            self._cv_writer.release()
            self._cv_writer = None


def _media_abs_path(relative_path):
    return Path(settings.MEDIA_ROOT).resolve() / relative_path


def _delete_temp_file(relative_path):
    if not relative_path:
        return
    media_root = Path(settings.MEDIA_ROOT).resolve()
    target = (media_root / relative_path).resolve()
    if media_root in target.parents and target.is_file():
        target.unlink(missing_ok=True)


def _close_input_container(container, job_id):
    try:
        container.close()
    except av.error.FFmpegError:
        logger.exception("Could not close the input container for job %s.", job_id)


def _claim_video_job(job):
    """Claim a queued job without overwriting a concurrent pause or cancel."""
    started_at = timezone.now()
    claimed = VideoProcessingJob.objects.filter(
        pk=job.pk,
        status=VideoProcessingJob.Status.QUEUED,
    ).update(
        status=VideoProcessingJob.Status.PROCESSING,
        started_at=started_at,
    )
    if claimed:
        job.status = VideoProcessingJob.Status.PROCESSING
        job.started_at = started_at
        return True

    job.refresh_from_db(fields=["status", "started_at", "input_path"])
    if job.status == VideoProcessingJob.Status.CANCELLED:
        _delete_temp_file(job.input_path)
        VideoProcessingJob.objects.filter(
            pk=job.pk,
            status=VideoProcessingJob.Status.CANCELLED,
        ).update(input_path="")
        return False

    if job.status == VideoProcessingJob.Status.PAUSED:
        return job.started_at is None

    if (
        job.status == VideoProcessingJob.Status.PROCESSING
        and job.started_at is None
    ):
        claimed = VideoProcessingJob.objects.filter(
            pk=job.pk,
            status=VideoProcessingJob.Status.PROCESSING,
            started_at__isnull=True,
        ).update(started_at=started_at)
        if claimed:
            job.started_at = started_at
        return bool(claimed)

    return False


def _draw_cached_detections(
    frame,
    cached_detections,
    box_color,
    privacy_enabled,
    blur_mode,
    show_confidence=True,
):
    rendered = frame.copy()
    if not cached_detections:
        return rendered
    img_h, img_w = rendered.shape[:2]
    font_scale = max(0.48, min(0.9, img_w / 1100.0))
    thickness = max(3, min(4, int(round(img_w / 480.0))))
    for item in cached_detections:
        x, y, w, h = item["box"]
        x = max(0, min(img_w - 1, x))
        y = max(0, min(img_h - 1, y))
        w = max(1, min(img_w - x, w))
        h = max(1, min(img_h - y, h))
        right = min(img_w - 1, x + w - 1)
        bottom = min(img_h - 1, y + h - 1)
        if privacy_enabled:
            region = rendered[y:y + h, x:x + w]
            if region.size:
                if blur_mode == "gaussian":
                    kw = max(15, (w // 5) | 1)
                    kh = max(15, (h // 5) | 1)
                    rendered[y:y + h, x:x + w] = cv2.GaussianBlur(region, (kw, kh), 0)
                else:
                    small = cv2.resize(region, (max(1, w // 12), max(1, h // 12)))
                    rendered[y:y + h, x:x + w] = cv2.resize(
                        small, (w, h), interpolation=cv2.INTER_NEAREST
                    )
        cv2.rectangle(rendered, (x, y), (right, bottom), box_color, thickness)
        label = f"ID {item['track_id']}"
        if show_confidence and item.get("confidence") is not None:
            label = f"{label} ({item['confidence'] * 100:.0f}%)"
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness - 1)
        )
        label_y = max(text_h + 8, y - 6)
        bg_top = max(0, label_y - text_h - 6)
        label_x = x if x + text_w + 10 <= img_w else max(0, x - text_w - 10)
        bg_right = min(img_w - 1, label_x + text_w + 10)
        cv2.rectangle(
            rendered,
            (label_x, bg_top),
            (bg_right, min(img_h - 1, label_y + baseline)),
            box_color,
            -1,
        )
        cv2.putText(
            rendered,
            label,
            (label_x + 5, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )
    return rendered


def run_video_processing_job(job_id):
    """Execute frame-by-frame face detection for one VideoProcessingJob."""
    close_old_connections()
    try:
        job = VideoProcessingJob.objects.select_related("session", "visitor").get(
            job_id=job_id
        )
    except VideoProcessingJob.DoesNotExist:
        logger.warning("VideoProcessingJob %s does not exist.", job_id)
        return

    if not _claim_video_job(job):
        return

    input_abs = _media_abs_path(job.input_path)
    if not input_abs.is_file():
        _mark_job_failed(job, "Uploaded video file is no longer available.")
        return

    output_rel = f"temp_videos/{job.visitor_id}/{job.job_id}.mp4"
    output_abs = _media_abs_path(output_rel)

    job_settings = job.settings_json or {}
    faces_enabled = bool(job_settings.get("faces_enabled", True))
    eyes_enabled = bool(job_settings.get("eyes_enabled", True))
    smiles_enabled = bool(job_settings.get("smiles_enabled", False))
    privacy_enabled = bool(job_settings.get("privacy_enabled", False))
    small_face_mode = bool(job_settings.get("small_face_mode", True))
    processing_mode = job_settings.get("processing_mode", "balanced")
    blur_mode = job_settings.get("blur_mode", "pixelate")
    landmarks_enabled = bool(job_settings.get("landmarks_enabled", False))
    show_confidence = bool(job_settings.get("show_confidence", True))
    box_color = job_settings.get("box_color", "sky")

    processor = VisionFrameProcessor(
        model_name=job.model_used,
        confidence_threshold=job.confidence_threshold,
        min_face_size=job.min_face_size,
        box_color=box_color,
        blur_mode=blur_mode,
        landmarks_enabled=landmarks_enabled,
        show_confidence=show_confidence,
    )

    job.model_used = processor.active_model
    job.save(update_fields=["model_used"])

    try:
        container = av.open(str(input_abs), mode="r")
    except (av.error.FFmpegError, OSError, ValueError):
        logger.exception("Could not open video job %s with FFmpeg.", job_id)
        _delete_temp_file(job.input_path)
        _mark_job_failed(
            job,
            "FFmpeg could not open this video. The file may be corrupted or use an unsupported codec.",
        )
        return

    try:
        video_streams = container.streams.video
    except av.error.FFmpegError:
        logger.exception("Could not read video streams for job %s.", job_id)
        _close_input_container(container, job_id)
        _delete_temp_file(job.input_path)
        _mark_job_failed(
            job,
            "FFmpeg could not read this video's stream metadata. The file may be corrupted.",
        )
        return
    if not video_streams:
        _close_input_container(container, job_id)
        _delete_temp_file(job.input_path)
        _mark_job_failed(job, "Uploaded video does not contain a decodable video stream.")
        return
    video_stream = video_streams[0]
    codec = video_stream.codec_context.name or "unknown"
    logger.info(
        "Opened video job %s for decoding (codec=%s, fps=%.3f, size=%dx%d, frames=%d).",
        job_id,
        codec,
        float(video_stream.average_rate or video_stream.base_rate or 0.0),
        int(video_stream.width or 0),
        int(video_stream.height or 0),
        int(video_stream.frames or 0),
    )

    writer = None
    started_clock = time.perf_counter()
    max_faces = 0
    current_face_count = 0
    total_face_detections = 0
    eye_detection_frames = 0
    smile_detection_frames = 0
    processed_frames_count = 0
    current_frame = 0
    result_buffer = []
    record_buffer = []
    total_saved_results = 0
    cached_detections = []

    try:
        src_w = job.width or int(video_stream.width or 640)
        src_h = job.height or int(video_stream.height or 480)
        stream_rate = video_stream.average_rate or video_stream.base_rate or 0.0
        src_fps = job.source_fps or float(stream_rate or 24.0)
        if src_fps <= 0 or src_fps > 240:
            src_fps = 24.0
        total_frames = job.total_frames or int(video_stream.frames or 0)
        out_w = 0
        out_h = 0
        logger.info(
            "Video job %s detected model=%s profile=%s small_face_mode=%s.",
            job_id,
            processor.active_model,
            processing_mode,
            small_face_mode,
        )

        frame_skip = max(1, int(job.frame_skip or 1))
        last_db_sync = time.perf_counter()
        sample_interval = max(1, int(round(src_fps * 2)))

        try:
            decoded_frames = container.decode(video_stream)
            for decoded_frame in decoded_frames:
                # Cooperative pause / cancel check every 5 frames
                if current_frame % 5 == 0:
                    status = (
                        VideoProcessingJob.objects.filter(pk=job.pk)
                        .values_list("status", flat=True)
                        .first()
                    )
                    if status == VideoProcessingJob.Status.CANCELLED:
                        raise InterruptedError("Cancelled by visitor.")
                    pause_started = time.perf_counter()
                    while status == VideoProcessingJob.Status.PAUSED:
                        if time.perf_counter() - pause_started > PAUSE_MAX_WAIT_SECONDS:
                            raise TimeoutError("Paused video job timed out.")
                        time.sleep(0.35)
                        status = (
                            VideoProcessingJob.objects.filter(pk=job.pk)
                            .values_list("status", flat=True)
                            .first()
                        )
                        if status == VideoProcessingJob.Status.CANCELLED:
                            raise InterruptedError("Cancelled by visitor.")

                try:
                    frame = decoded_frame.to_ndarray(format="bgr24")
                except (av.error.FFmpegError, ValueError) as exc:
                    raise RuntimeError(
                        f"Could not convert decoded video frame {current_frame} to BGR."
                    ) from exc
                if frame is None or not frame.size:
                    raise RuntimeError(
                        f"Video decoder returned an empty frame at index {current_frame}."
                    )

                if writer is None:
                    src_h, src_w = frame.shape[:2]
                    out_scale = min(1.0, 1280.0 / max(src_w, src_h, 1))
                    out_w = max(2, int(round(src_w * out_scale)))
                    out_h = max(2, int(round(src_h * out_scale)))
                    writer = StreamingVideoWriter(output_abs, out_w, out_h, src_fps)
                    out_w, out_h = writer.width, writer.height
                    logger.info(
                        "Video job %s first decoded frame is %dx%d BGR.",
                        job_id,
                        src_w,
                        src_h,
                    )

                if current_frame % frame_skip == 0:
                    rendered, stats = processor.process_highres(
                        frame,
                        faces_enabled=faces_enabled,
                        eyes_enabled=eyes_enabled,
                        smiles_enabled=smiles_enabled,
                        privacy_enabled=privacy_enabled,
                        processing_mode=processing_mode,
                        small_face_mode=small_face_mode,
                        draw_hud=True,
                        draw_privacy_boxes=True,
                    )
                    processed_frames_count += 1
                    face_count = stats["face_count"]
                    eye_count = stats["eye_count"]
                    smile_count = stats["smile_count"]
                    max_faces = max(max_faces, face_count)
                    current_face_count = face_count
                    total_face_detections += face_count
                    eye_detection_frames += int(eye_count > 0)
                    smile_detection_frames += int(smile_count > 0)
                    cached_detections = stats["detections"]
                    logger.debug(
                        "Video job %s frame %d: %d faces detected in %.2f ms.",
                        job_id,
                        current_frame,
                        face_count,
                        stats["processing_time_ms"],
                    )

                    if total_saved_results < MAX_RESULT_ROWS_PER_JOB:
                        for det in cached_detections:
                            if total_saved_results >= MAX_RESULT_ROWS_PER_JOB:
                                break
                            bx, by, bw, bh = det["box"]
                            result_buffer.append(
                                DetectionResult(
                                    session=job.session,
                                    video_job=job,
                                    frame_index=current_frame,
                                    track_id=det["track_id"],
                                    bbox_x=bx,
                                    bbox_y=by,
                                    bbox_w=bw,
                                    bbox_h=bh,
                                    confidence=det.get("confidence"),
                                    eye_count=det["eye_count"],
                                    smile_count=det["smile_count"],
                                    landmarks_json=det.get("landmarks", []),
                                )
                            )
                            total_saved_results += 1

                    if current_frame % sample_interval == 0:
                        record_buffer.append(
                            DetectionRecord(
                                session=job.session,
                                face_count=face_count,
                                eye_count=eye_count,
                                smile_count=smile_count,
                            )
                        )
                else:
                    current_face_count = len(cached_detections)
                    rendered = _draw_cached_detections(
                        frame,
                        cached_detections,
                        processor.box_color,
                        privacy_enabled,
                        blur_mode,
                        show_confidence=show_confidence,
                    )

                if out_scale < 1.0:
                    rendered = cv2.resize(
                        rendered, (out_w, out_h), interpolation=cv2.INTER_AREA
                    )
                writer.write(rendered)
                current_frame += 1

                now = time.perf_counter()
                if now - last_db_sync >= 0.4:
                    elapsed = max(now - started_clock, 1e-6)
                    effective_total = max(total_frames, current_frame, 1)
                    progress = min(99.0, (current_frame / effective_total) * 100.0)
                    VideoProcessingJob.objects.filter(pk=job.pk).exclude(
                        status__in=[
                            VideoProcessingJob.Status.PAUSED,
                            VideoProcessingJob.Status.CANCELLED,
                        ]
                    ).update(
                        current_frame=current_frame,
                        total_frames=effective_total,
                        progress_percent=round(progress, 1),
                        processed_fps=round(current_frame / elapsed, 2),
                        max_faces=max_faces,
                        current_face_count=current_face_count,
                        total_face_detections=total_face_detections,
                        eye_detection_frames=eye_detection_frames,
                        smile_detection_frames=smile_detection_frames,
                        processing_time_seconds=round(elapsed, 2),
                    )
                    if result_buffer:
                        DetectionResult.objects.bulk_create(result_buffer)
                        result_buffer.clear()
                    if record_buffer:
                        DetectionRecord.objects.bulk_create(record_buffer)
                        record_buffer.clear()
                    last_db_sync = now
        except av.error.FFmpegError as exc:
            raise RuntimeError(
                f"Video decoding failed after {current_frame} readable frames. "
                "The file may be truncated or corrupted."
            ) from exc

        if current_frame == 0:
            raise RuntimeError(
                "Uploaded video contains no readable frames. "
                "Check that its codec is supported and the file is not corrupted."
            )
        logger.info(
            "Video job %s reached decoder end after %d readable frames "
            "(reported total=%d).",
            job_id,
            current_frame,
            total_frames,
        )

        if result_buffer:
            DetectionResult.objects.bulk_create(result_buffer)
        if record_buffer:
            DetectionRecord.objects.bulk_create(record_buffer)

        writer.close()
        writer = None

        elapsed = max(time.perf_counter() - started_clock, 1e-6)
        avg_fps = current_frame / elapsed
        final_total = max(current_frame, 1)
        logger.info(
            "Video job %s completed: decoded=%d, detected_frames=%d, faces=%d, "
            "max_simultaneous=%d, duration=%.2fs, processing_fps=%.2f.",
            job_id,
            current_frame,
            processed_frames_count,
            total_face_detections,
            max_faces,
            elapsed,
            avg_fps,
        )

        VideoProcessingJob.objects.filter(pk=job.pk).update(
            status=VideoProcessingJob.Status.COMPLETED,
            output_path=output_rel,
            progress_percent=100.0,
            current_frame=current_frame,
            total_frames=final_total,
            width=out_w,
            height=out_h,
            source_fps=round(src_fps, 2),
            processed_fps=round(avg_fps, 2),
            max_faces=max_faces,
            current_face_count=current_face_count,
            total_face_detections=total_face_detections,
            eye_detection_frames=eye_detection_frames,
            smile_detection_frames=smile_detection_frames,
            processing_time_seconds=round(elapsed, 2),
            completed_at=timezone.now(),
        )
        DetectionSession.objects.filter(pk=job.session_id).update(
            status=DetectionSession.Status.COMPLETED,
            model_name=processor.active_model,
            total_frames=current_frame,
            max_faces=max_faces,
            total_face_detections=total_face_detections,
            eye_detection_frames=eye_detection_frames,
            smile_detection_frames=smile_detection_frames,
            average_fps=round(avg_fps, 2),
            processing_duration_ms=round(elapsed * 1000.0, 2),
            ended_at=timezone.now(),
        )

    except InterruptedError:
        logger.info("VideoProcessingJob %s cancelled.", job_id)
        if writer is not None:
            writer.close()
            writer = None
        _delete_temp_file(output_rel)
        VideoProcessingJob.objects.filter(pk=job.pk).update(
            status=VideoProcessingJob.Status.CANCELLED,
            output_path="",
            completed_at=timezone.now(),
        )
        DetectionSession.objects.filter(pk=job.session_id).update(
            status=DetectionSession.Status.FAILED,
            ended_at=timezone.now(),
        )
    except Exception as exc:
        logger.exception("VideoProcessingJob %s failed.", job_id)
        if writer is not None:
            writer.close()
            writer = None
        _delete_temp_file(output_rel)
        _mark_job_failed(job, str(exc))
    finally:
        if writer is not None:
            try:
                writer.close()
            except Exception:
                logger.exception("Could not close the output writer for job %s.", job_id)
        _close_input_container(container, job_id)
        _delete_temp_file(job.input_path)
        VideoProcessingJob.objects.filter(pk=job.pk).update(input_path="")
        close_old_connections()


def _mark_job_failed(job, message):
    updated = VideoProcessingJob.objects.filter(
        pk=job.pk,
        status__in=[
            VideoProcessingJob.Status.QUEUED,
            VideoProcessingJob.Status.PROCESSING,
            VideoProcessingJob.Status.PAUSED,
        ],
    ).update(
        status=VideoProcessingJob.Status.FAILED,
        error_message=message[:1000],
        completed_at=timezone.now(),
    )
    if updated:
        DetectionSession.objects.filter(pk=job.session_id).update(
            status=DetectionSession.Status.FAILED,
            ended_at=timezone.now(),
        )
