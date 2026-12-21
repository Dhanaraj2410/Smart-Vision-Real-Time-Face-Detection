import asyncio
import base64
import csv
from io import BytesIO
import json
import logging
import mimetypes
import os
from pathlib import Path
import re
import uuid

import cv2
import numpy as np
from PIL import Image, ImageOps
from aiortc import RTCPeerConnection, RTCSessionDescription
from aiortc.exceptions import InvalidAccessError, InvalidStateError
from asgiref.sync import sync_to_async
from django.conf import settings
from django.contrib import messages
from django.core.exceptions import ImproperlyConfigured, ValidationError
from django.core.files.base import File
from django.core.paginator import Paginator
from django.db import DatabaseError, transaction
from django.db.models import Avg, Count, Q, Sum
from django.http import (
    FileResponse,
    Http404,
    HttpResponse,
    HttpResponseBadRequest,
    HttpResponseNotAllowed,
    JsonResponse,
)
from django.shortcuts import get_object_or_404, redirect, render
from django.utils import timezone
from django.views.decorators.csrf import csrf_protect
from django.views.decorators.http import require_GET, require_POST

from smart_vision import config as cv_config
from smart_vision.detector import assess_image_quality, extract_face_crops

from .forms import (
    GalleryFilterForm,
    ImageDetectionForm,
    RecordingUploadForm,
    ScreenshotUploadForm,
    SessionHistoryFilterForm,
    VideoUploadForm,
    VisitorRetentionForm,
)
from .ice import new_ice_configuration
from .exports import history_payload, session_payload
from .models import (
    DetectionResult,
    DetectionSession,
    ImageProcessingRecord,
    SavedRecording,
    SavedScreenshot,
    VideoProcessingJob,
    VisitorIdentity,
)
from .processing import VisionFrameProcessor
from .querysets import filtered_history_queryset, visitor_sessions
from .streaming import (
    WebRTCSession,
    active_sessions,
    activate_session,
    finalize_session,
    release_session_reservation,
    reserve_session_slot,
)
from .validators import probe_video_metadata
from .video_jobs import dispatch_video_job

logger = logging.getLogger(__name__)
MAX_SIGNALING_BYTES = 1024 * 1024
SESSION_HISTORY_PAGE_SIZE = 25
GALLERY_PAGE_SIZE = 12
SESSION_SAMPLE_PAGE_SIZE = 50
ICE_GATHERING_TIMEOUT = 5
MAX_CONCURRENT_VIDEO_JOBS_PER_VISITOR = 2


def _workspace_context():
    return {
        "box_color_presets": [
            {"key": key, "label": label}
            for key, (label, _) in cv_config.BOX_COLOR_PRESETS.items()
        ],
        "yunet_info": cv_config.YUNET_MODEL_INFO,
        "max_image_bytes": settings.MAX_IMAGE_UPLOAD_SIZE,
        "max_video_bytes": settings.MAX_VIDEO_UPLOAD_SIZE,
        "max_video_duration": settings.MAX_VIDEO_DURATION_SECONDS,
    }


def _safe_media_path(rel_path):
    if not rel_path:
        return None
    media_root = Path(settings.MEDIA_ROOT).resolve()
    target = (media_root / rel_path).resolve()
    if media_root not in target.parents:
        return None
    return target


def _remove_temp_file(rel_path):
    target = _safe_media_path(rel_path)
    if target is not None and target.is_file():
        target.unlink(missing_ok=True)


def _decode_uploaded_image_bgr(upload):
    upload.seek(0)
    with Image.open(upload) as pil_img:
        pil_img = ImageOps.exif_transpose(pil_img)
        if pil_img.mode not in {"RGB", "RGBA"}:
            pil_img = pil_img.convert("RGB")
        rgb_array = np.array(pil_img)
        if rgb_array.ndim == 2:
            return cv2.cvtColor(rgb_array, cv2.COLOR_GRAY2BGR)
        if rgb_array.shape[2] == 4:
            rgb_array = cv2.cvtColor(rgb_array, cv2.COLOR_RGBA2RGB)
        return cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)


async def wait_for_ice_gathering(peer, timeout=ICE_GATHERING_TIMEOUT):
    if peer.iceGatheringState == "complete":
        return
    done = asyncio.Event()

    @peer.on("icegatheringstatechange")
    def on_change():
        if peer.iceGatheringState == "complete":
            done.set()

    try:
        await asyncio.wait_for(done.wait(), timeout=timeout)
    except asyncio.TimeoutError:
        logger.warning("WebRTC ICE gathering did not complete within %ss.", timeout)


def live(request):
    try:
        _, browser_ice_servers = new_ice_configuration()
        ice_error = None
    except ImproperlyConfigured:
        logger.exception("WebRTC ICE settings are invalid.")
        browser_ice_servers = []
        ice_error = (
            "Live detection is not configured on this server. "
            "Please try again later."
        )
    context = {
        "browser_ice_servers": browser_ice_servers,
        "max_recording_bytes": settings.MAX_UPLOAD_SIZE,
        "ice_error": ice_error,
        **_workspace_context(),
    }
    return render(request, "detection/live.html", context)


def image_workspace(request):
    return render(request, "detection/image.html", _workspace_context())


def video_workspace(request):
    return render(request, "detection/video.html", _workspace_context())


@require_POST
def detect_image_api(request):
    form = ImageDetectionForm(request.POST, request.FILES)
    if not form.is_valid():
        return JsonResponse({"errors": form.errors.get_json_data()}, status=400)

    upload = form.cleaned_data["image"]
    metadata = getattr(form, "image_metadata", {})
    model_name = form.cleaned_data.get("model_name") or settings.DEFAULT_DETECTOR_MODEL
    confidence = form.cleaned_data.get("confidence_threshold")
    confidence = (
        cv_config.DEFAULT_UPLOAD_CONFIDENCE_THRESHOLD
        if confidence is None
        else float(confidence)
    )
    min_face_size = (
        form.cleaned_data.get("min_face_size")
        or cv_config.DEFAULT_UPLOAD_MIN_FACE_SIZE
    )
    processing_mode = form.cleaned_data.get("processing_mode") or "balanced"
    small_face_mode = (
        True
        if "small_face_mode" not in request.POST
        else bool(form.cleaned_data.get("small_face_mode"))
    )
    box_color = form.cleaned_data.get("box_color") or "sky"
    blur_mode = form.cleaned_data.get("blur_mode") or "pixelate"
    eyes_enabled = bool(form.cleaned_data.get("eyes_enabled"))
    smiles_enabled = bool(form.cleaned_data.get("smiles_enabled"))
    landmarks_enabled = bool(form.cleaned_data.get("landmarks_enabled"))
    privacy_enabled = bool(form.cleaned_data.get("privacy_enabled"))
    show_confidence = (
        True
        if "show_confidence" not in request.POST
        else bool(form.cleaned_data.get("show_confidence"))
    )
    include_crops = bool(form.cleaned_data.get("include_crops"))
    align_crops = bool(form.cleaned_data.get("align_crops"))

    try:
        bgr_image = _decode_uploaded_image_bgr(upload)
    except (OSError, ValueError, cv2.error):
        return JsonResponse(
            {"error": "Could not decode the uploaded image."},
            status=400,
        )

    quality = assess_image_quality(bgr_image)
    try:
        processor = VisionFrameProcessor(
            model_name=model_name,
            confidence_threshold=confidence,
            min_face_size=min_face_size,
            box_color=box_color,
            blur_mode=blur_mode,
            landmarks_enabled=landmarks_enabled,
            show_confidence=show_confidence,
        )
        rendered, stats = processor.process_highres(
            bgr_image,
            faces_enabled=True,
            eyes_enabled=eyes_enabled,
            smiles_enabled=smiles_enabled,
            privacy_enabled=privacy_enabled,
            max_detect_dim=1280,
            processing_mode=processing_mode,
            small_face_mode=small_face_mode,
            draw_hud=False,
            reset_tracker=True,
        )
    except (RuntimeError, ValueError, cv2.error):
        logger.exception("Image face detection failed using model %s.", model_name)
        return JsonResponse(
            {
                "error": (
                    "Face detection failed. Check the selected detector and "
                    "processing settings, then try again."
                )
            },
            status=500,
        )

    img_format = (metadata.get("format") or "JPEG").upper()
    ext_map = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}
    out_ext = ext_map.get(img_format, ".jpg")
    record_uuid = uuid.uuid4()
    rel_path = f"temp_images/{request.visitor_id}/{record_uuid}{out_ext}"
    abs_path = _safe_media_path(rel_path)
    abs_path.parent.mkdir(parents=True, exist_ok=True)

    encode_params = []
    if out_ext == ".jpg":
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, 92]
    elif out_ext == ".webp":
        encode_params = [cv2.IMWRITE_WEBP_QUALITY, 90]

    ok, encoded = cv2.imencode(out_ext, rendered, encode_params)
    if not ok:
        return JsonResponse(
            {"error": "Could not encode the annotated output image."},
            status=500,
        )
    abs_path.write_bytes(encoded.tobytes())

    crops_payload = []
    if include_crops and not privacy_enabled and stats["detections"]:
        raw_results = [
            {
                "box": tuple(d["box"]),
                "landmarks": d.get("landmarks", []),
            }
            for d in stats["detections"]
        ]
        for crop_item in extract_face_crops(bgr_image, raw_results, align=align_crops):
            ok_crop, crop_buf = cv2.imencode(
                ".jpg", crop_item["image"], [cv2.IMWRITE_JPEG_QUALITY, 90]
            )
            if ok_crop:
                det = stats["detections"][crop_item["index"]]
                crops_payload.append(
                    {
                        "track_id": det["track_id"],
                        "confidence": det["confidence"],
                        "aligned": crop_item.get("aligned", False),
                        "data_url": (
                            "data:image/jpeg;base64,"
                            + base64.b64encode(crop_buf.tobytes()).decode("ascii")
                        ),
                    }
                )

    visitor, _ = VisitorIdentity.objects.get_or_create(visitor_id=request.visitor_id)
    now = timezone.now()
    img_h, img_w = bgr_image.shape[:2]
    settings_snapshot = {
        "model_name": processor.active_model,
        "confidence_threshold": confidence,
        "min_face_size": min_face_size,
        "processing_mode": processing_mode,
        "small_face_mode": small_face_mode,
        "box_color": box_color,
        "blur_mode": blur_mode,
        "eyes_enabled": eyes_enabled,
        "smiles_enabled": smiles_enabled,
        "landmarks_enabled": landmarks_enabled,
        "privacy_enabled": privacy_enabled,
        "show_confidence": show_confidence,
    }
    session = DetectionSession.objects.create(
        visitor=visitor,
        mode=DetectionSession.Mode.IMAGE,
        model_name=processor.active_model,
        ended_at=now,
        total_frames=1,
        max_faces=stats["face_count"],
        total_face_detections=stats["face_count"],
        eye_detection_frames=int(stats["eye_count"] > 0),
        smile_detection_frames=int(stats["smile_count"] > 0),
        average_fps=round(stats["fps"], 2),
        processing_duration_ms=stats["processing_time_ms"],
        settings_snapshot=settings_snapshot,
        status=DetectionSession.Status.COMPLETED,
    )
    record = ImageProcessingRecord.objects.create(
        record_id=record_uuid,
        visitor=visitor,
        session=session,
        original_filename=Path(upload.name).name[:255],
        image_format=img_format,
        width=int(img_w),
        height=int(img_h),
        file_size_bytes=int(upload.size),
        model_used=processor.active_model,
        confidence_threshold=confidence,
        min_face_size=min_face_size,
        faces_detected=stats["face_count"],
        eye_detections=stats["eye_count"],
        smile_detections=stats["smile_count"],
        processing_time_ms=stats["processing_time_ms"],
        quality_metrics=quality,
        detections_json=stats["detections"],
        settings_json=settings_snapshot,
        temp_annotated_path=rel_path,
    )
    if stats["detections"]:
        DetectionResult.objects.bulk_create(
            [
                DetectionResult(
                    session=session,
                    image_record=record,
                    frame_index=0,
                    track_id=det["track_id"],
                    bbox_x=det["box"][0],
                    bbox_y=det["box"][1],
                    bbox_w=det["box"][2],
                    bbox_h=det["box"][3],
                    confidence=det.get("confidence"),
                    eye_count=det["eye_count"],
                    smile_count=det["smile_count"],
                    landmarks_json=det.get("landmarks", []),
                )
                for det in stats["detections"]
            ]
        )

    return JsonResponse(
        {
            "record_id": str(record.record_id),
            "session_id": str(session.session_id),
            "image_url": f"/detect/api/images/{record.record_id}/result/",
            "download_url": f"/detect/api/images/{record.record_id}/download/",
            "csv_url": f"/detect/api/images/{record.record_id}/export.csv",
            "save_url": f"/detect/api/images/{record.record_id}/save/",
            "clear_url": f"/detect/api/images/{record.record_id}/clear/",
            "metadata": {
                "filename": record.original_filename,
                "format": record.image_format,
                "width": record.width,
                "height": record.height,
                "file_size_bytes": record.file_size_bytes,
            },
            "stats": {
                "face_count": record.faces_detected,
                "eye_count": record.eye_detections,
                "smile_count": record.smile_detections,
                "processing_time_ms": record.processing_time_ms,
                "model_used": record.model_used,
                "supports_confidence": processor.detector.supports_confidence,
                "processing_mode": processing_mode,
                "small_face_mode": small_face_mode,
                "tile_count": stats["tile_count"],
            },
            "quality": quality,
            "detections": stats["detections"],
            "crops": crops_payload,
        },
        status=201,
    )


@require_GET
def image_result_file(request, record_id):
    record = get_object_or_404(
        ImageProcessingRecord,
        record_id=record_id,
        visitor_id=request.visitor_id,
    )
    abs_path = _safe_media_path(record.temp_annotated_path)
    if abs_path is None or not abs_path.is_file():
        raise Http404("Annotated image is no longer available.")
    content_type = mimetypes.guess_type(abs_path.name)[0] or "image/jpeg"
    return private_media_response(abs_path.open("rb"), content_type=content_type)


@require_GET
def image_download_file(request, record_id):
    record = get_object_or_404(
        ImageProcessingRecord,
        record_id=record_id,
        visitor_id=request.visitor_id,
    )
    abs_path = _safe_media_path(record.temp_annotated_path)
    if abs_path is None or not abs_path.is_file():
        raise Http404("Annotated image is no longer available.")
    content_type = mimetypes.guess_type(abs_path.name)[0] or "image/jpeg"
    response = private_media_response(abs_path.open("rb"), content_type=content_type)
    stem = Path(record.original_filename).stem or "smart-vision"
    response["Content-Disposition"] = (
        f'attachment; filename="{stem}-detected{abs_path.suffix}"'
    )
    return response


@require_GET
def export_image_csv(request, record_id):
    record = get_object_or_404(
        ImageProcessingRecord,
        record_id=record_id,
        visitor_id=request.visitor_id,
    )
    response = HttpResponse("\ufeff", content_type="text/csv; charset=utf-8")
    response["Content-Disposition"] = (
        f'attachment; filename="smart-vision-image-{record.record_id}.csv"'
    )
    writer = csv.writer(response)
    writer.writerow(["Metric", "Value"])
    writer.writerow(["Record ID", record.record_id])
    writer.writerow(["Filename", record.original_filename])
    writer.writerow(["Resolution", f"{record.width}x{record.height}"])
    writer.writerow(["Format", record.image_format])
    writer.writerow(["Model", record.model_used])
    writer.writerow(["Faces detected", record.faces_detected])
    writer.writerow(["Eye detections", record.eye_detections])
    writer.writerow(["Smile-pattern detections", record.smile_detections])
    writer.writerow(["Processing time (ms)", f"{record.processing_time_ms:.2f}"])
    writer.writerow([])
    writer.writerow(["Face ID", "X", "Y", "Width", "Height", "Confidence", "Eyes", "Smiles"])
    for det in record.detections_json:
        bx, by, bw, bh = det.get("box", [0, 0, 0, 0])
        conf = det.get("confidence")
        writer.writerow(
            [
                det.get("track_id", ""),
                bx,
                by,
                bw,
                bh,
                f"{conf:.4f}" if conf is not None else "N/A",
                det.get("eye_count", 0),
                det.get("smile_count", 0),
            ]
        )
    return response


@require_POST
def save_image_to_gallery(request, record_id):
    record = get_object_or_404(
        ImageProcessingRecord.objects.select_related("visitor", "session"),
        record_id=record_id,
        visitor_id=request.visitor_id,
    )
    abs_path = _safe_media_path(record.temp_annotated_path)
    if abs_path is None or not abs_path.is_file():
        return JsonResponse(
            {"error": "Annotated image expired. Please run detection again."},
            status=404,
        )
    if record.is_saved:
        existing = record.session.screenshots.first()
        if existing:
            return JsonResponse(
                {
                    "id": existing.pk,
                    "url": f"/detect/screenshots/{existing.pk}/",
                    "already_saved": True,
                }
            )

    with abs_path.open("rb") as source:
        screenshot = SavedScreenshot(
            visitor=record.visitor,
            session=record.session,
            source_mode=SavedScreenshot.SourceMode.IMAGE,
            title=record.original_filename[:160],
            faces_detected=record.faces_detected,
        )
        screenshot.image.save(
            f"image-{record.record_id}{abs_path.suffix}",
            File(source),
            save=False,
        )
    screenshot.full_clean()
    screenshot.save()
    screenshot.image.close()

    record.is_saved = True
    record.save(update_fields=["is_saved"])
    return JsonResponse(
        {
            "id": screenshot.pk,
            "url": f"/detect/screenshots/{screenshot.pk}/",
        },
        status=201,
    )


@require_POST
def clear_image_temp(request, record_id):
    record = get_object_or_404(
        ImageProcessingRecord,
        record_id=record_id,
        visitor_id=request.visitor_id,
    )
    _remove_temp_file(record.temp_annotated_path)
    record.temp_annotated_path = ""
    record.save(update_fields=["temp_annotated_path"])
    return JsonResponse({"status": "cleared"})


@require_POST
def create_video_job(request):
    form = VideoUploadForm(request.POST, request.FILES)
    if not form.is_valid():
        return JsonResponse({"errors": form.errors.get_json_data()}, status=400)

    active_count = VideoProcessingJob.objects.filter(
        visitor_id=request.visitor_id,
        status__in=[
            VideoProcessingJob.Status.QUEUED,
            VideoProcessingJob.Status.PROCESSING,
            VideoProcessingJob.Status.PAUSED,
        ],
    ).count()
    if active_count >= MAX_CONCURRENT_VIDEO_JOBS_PER_VISITOR:
        return JsonResponse(
            {
                "error": (
                    "You already have active video processing jobs running. "
                    "Please wait or cancel one before starting another."
                )
            },
            status=429,
        )

    upload = form.cleaned_data["video"]
    video_format = getattr(form, "video_format", "mp4")
    job_uuid = uuid.uuid4()
    input_rel = f"temp_uploads/{request.visitor_id}/{job_uuid}.{video_format}"
    input_abs = _safe_media_path(input_rel)
    input_abs.parent.mkdir(parents=True, exist_ok=True)

    with input_abs.open("wb") as dest:
        for chunk in upload.chunks():
            dest.write(chunk)

    try:
        meta = probe_video_metadata(input_abs)
    except ValidationError as exc:
        input_abs.unlink(missing_ok=True)
        return JsonResponse({"error": " ".join(exc.messages)}, status=400)

    model_name = form.cleaned_data.get("model_name") or settings.DEFAULT_DETECTOR_MODEL
    confidence = form.cleaned_data.get("confidence_threshold")
    confidence = (
        cv_config.DEFAULT_VIDEO_CONFIDENCE_THRESHOLD
        if confidence is None
        else float(confidence)
    )
    min_face_size = (
        form.cleaned_data.get("min_face_size")
        or cv_config.DEFAULT_VIDEO_MIN_FACE_SIZE
    )
    processing_mode = form.cleaned_data.get("processing_mode") or "balanced"
    small_face_mode = (
        True
        if "small_face_mode" not in request.POST
        else bool(form.cleaned_data.get("small_face_mode"))
    )
    frame_skip = form.cleaned_data.get("frame_skip") or 1
    box_color = form.cleaned_data.get("box_color") or "sky"
    blur_mode = form.cleaned_data.get("blur_mode") or "pixelate"
    eyes_enabled = bool(form.cleaned_data.get("eyes_enabled"))
    smiles_enabled = bool(form.cleaned_data.get("smiles_enabled"))
    landmarks_enabled = bool(form.cleaned_data.get("landmarks_enabled"))
    privacy_enabled = bool(form.cleaned_data.get("privacy_enabled"))
    show_confidence = (
        True
        if "show_confidence" not in request.POST
        else bool(form.cleaned_data.get("show_confidence"))
    )

    settings_snapshot = {
        "model_name": model_name,
        "confidence_threshold": confidence,
        "min_face_size": min_face_size,
        "processing_mode": processing_mode,
        "small_face_mode": small_face_mode,
        "frame_skip": frame_skip,
        "box_color": box_color,
        "blur_mode": blur_mode,
        "eyes_enabled": eyes_enabled,
        "smiles_enabled": smiles_enabled,
        "landmarks_enabled": landmarks_enabled,
        "privacy_enabled": privacy_enabled,
        "show_confidence": show_confidence,
    }

    try:
        with transaction.atomic():
            visitor, _ = VisitorIdentity.objects.get_or_create(
                visitor_id=request.visitor_id
            )
            session = DetectionSession.objects.create(
                visitor=visitor,
                mode=DetectionSession.Mode.VIDEO,
                model_name=model_name,
                settings_snapshot=settings_snapshot,
                status=DetectionSession.Status.ACTIVE,
            )
            job = VideoProcessingJob.objects.create(
                job_id=job_uuid,
                visitor=visitor,
                session=session,
                original_filename=Path(upload.name).name[:255],
                video_format=video_format,
                file_size_bytes=int(upload.size),
                input_path=input_rel,
                status=VideoProcessingJob.Status.QUEUED,
                total_frames=meta["total_frames"],
                duration_seconds=meta["duration_seconds"],
                width=meta["width"],
                height=meta["height"],
                source_fps=meta["fps"],
                frame_skip=frame_skip,
                model_used=model_name,
                confidence_threshold=confidence,
                min_face_size=min_face_size,
                settings_json=settings_snapshot,
            )
    except DatabaseError:
        _remove_temp_file(input_rel)
        logger.exception("Could not save uploaded video job metadata.")
        return JsonResponse(
            {"error": "Video processing could not be started. Please try again."},
            status=503,
        )

    try:
        backend = dispatch_video_job(job)
    except Exception:
        logger.exception("Could not dispatch video processing job %s.", job.job_id)
        _remove_temp_file(input_rel)
        VideoProcessingJob.objects.filter(
            pk=job.pk,
            status=VideoProcessingJob.Status.QUEUED,
        ).update(
            status=VideoProcessingJob.Status.FAILED,
            input_path="",
            error_message="Video processing could not be started. Please try again.",
            completed_at=timezone.now(),
        )
        DetectionSession.objects.filter(
            pk=session.pk,
            status=DetectionSession.Status.ACTIVE,
        ).update(
            status=DetectionSession.Status.FAILED,
            ended_at=timezone.now(),
        )
        return JsonResponse(
            {"error": "Video processing could not be started. Please try again."},
            status=503,
        )

    return JsonResponse(
        {
            "job_id": str(job.job_id),
            "session_id": str(session.session_id),
            "backend": backend,
            "status_url": f"/detect/api/videos/jobs/{job.job_id}/status/",
            "metadata": meta,
        },
        status=201,
    )


def _serialize_video_job(job):
    has_output = bool(job.output_path) and (
        _safe_media_path(job.output_path) is not None
        and _safe_media_path(job.output_path).is_file()
    )
    return {
        "job_id": str(job.job_id),
        "session_id": str(job.session.session_id),
        "filename": job.original_filename,
        "status": job.status,
        "status_label": job.get_status_display(),
        "progress_percent": round(job.progress_percent, 1),
        "current_frame": job.current_frame,
        "total_frames": job.total_frames,
        "duration_seconds": round(job.duration_seconds, 2),
        "width": job.width,
        "height": job.height,
        "source_fps": round(job.source_fps, 2),
        "processed_fps": round(job.processed_fps, 2),
        "max_faces": job.max_faces,
        "current_face_count": job.current_face_count,
        "total_face_detections": job.total_face_detections,
        "eye_detection_frames": job.eye_detection_frames,
        "smile_detection_frames": job.smile_detection_frames,
        "processing_time_seconds": round(job.processing_time_seconds, 2),
        "model_used": job.model_used,
        "processing_mode": (job.settings_json or {}).get(
            "processing_mode", "balanced"
        ),
        "small_face_mode": (job.settings_json or {}).get("small_face_mode", True),
        "is_saved": job.is_saved,
        "error_message": job.error_message,
        "preview_url": (
            f"/detect/api/videos/jobs/{job.job_id}/result/"
            if job.status == VideoProcessingJob.Status.COMPLETED and has_output
            else None
        ),
        "download_url": (
            f"/detect/api/videos/jobs/{job.job_id}/download/"
            if job.status == VideoProcessingJob.Status.COMPLETED and has_output
            else None
        ),
        "save_url": (
            f"/detect/api/videos/jobs/{job.job_id}/save/"
            if job.status == VideoProcessingJob.Status.COMPLETED and has_output
            else None
        ),
        "csv_url": (
            f"/detect/api/videos/jobs/{job.job_id}/export.csv"
            if job.status == VideoProcessingJob.Status.COMPLETED
            else None
        ),
    }


@require_GET
def video_job_status(request, job_id):
    job = get_object_or_404(
        VideoProcessingJob.objects.select_related("session"),
        job_id=job_id,
        visitor_id=request.visitor_id,
    )
    return JsonResponse(_serialize_video_job(job))


@require_POST
def pause_video_job(request, job_id):
    job = get_object_or_404(
        VideoProcessingJob.objects.select_related("session"),
        job_id=job_id,
        visitor_id=request.visitor_id,
    )
    if job.status not in {
        VideoProcessingJob.Status.QUEUED,
        VideoProcessingJob.Status.PROCESSING,
    }:
        return JsonResponse(
            {"error": "Only active video jobs can be paused."},
            status=400,
        )
    job.status = VideoProcessingJob.Status.PAUSED
    job.save(update_fields=["status"])
    return JsonResponse(_serialize_video_job(job))


@require_POST
def resume_video_job(request, job_id):
    job = get_object_or_404(
        VideoProcessingJob.objects.select_related("session"),
        job_id=job_id,
        visitor_id=request.visitor_id,
    )
    if job.status != VideoProcessingJob.Status.PAUSED:
        return JsonResponse(
            {"error": "Only paused video jobs can be resumed."},
            status=400,
        )
    job.status = VideoProcessingJob.Status.PROCESSING
    job.save(update_fields=["status"])
    return JsonResponse(_serialize_video_job(job))


@require_POST
def cancel_video_job(request, job_id):
    job = get_object_or_404(
        VideoProcessingJob.objects.select_related("session"),
        job_id=job_id,
        visitor_id=request.visitor_id,
    )
    if job.is_terminal:
        return JsonResponse(_serialize_video_job(job))

    was_queued = job.status == VideoProcessingJob.Status.QUEUED
    job.status = VideoProcessingJob.Status.CANCELLED
    job.completed_at = timezone.now()
    job.save(update_fields=["status", "completed_at"])

    if was_queued:
        _remove_temp_file(job.input_path)
        _remove_temp_file(job.output_path)
        job.input_path = ""
        job.output_path = ""
        job.save(update_fields=["input_path", "output_path"])
        DetectionSession.objects.filter(pk=job.session_id).update(
            status=DetectionSession.Status.FAILED,
            ended_at=timezone.now(),
        )

    return JsonResponse(_serialize_video_job(job))


@require_GET
def video_job_result(request, job_id):
    job = get_object_or_404(
        VideoProcessingJob,
        job_id=job_id,
        visitor_id=request.visitor_id,
    )
    abs_path = _safe_media_path(job.output_path)
    if abs_path is None or not abs_path.is_file():
        raise Http404("Processed video is no longer available.")
    response = range_media_response(
        request,
        abs_path.open("rb"),
        content_type="video/mp4",
    )
    response["Content-Disposition"] = f'inline; filename="{abs_path.name}"'
    return response


@require_GET
def video_job_download(request, job_id):
    job = get_object_or_404(
        VideoProcessingJob,
        job_id=job_id,
        visitor_id=request.visitor_id,
    )
    abs_path = _safe_media_path(job.output_path)
    if abs_path is None or not abs_path.is_file():
        raise Http404("Processed video is no longer available.")
    stem = Path(job.original_filename).stem or "smart-vision"
    response = private_media_response(abs_path.open("rb"), content_type="video/mp4")
    response["Content-Disposition"] = (
        f'attachment; filename="{stem}-detected.mp4"'
    )
    return response


@require_GET
def export_video_job_csv(request, job_id):
    job = get_object_or_404(
        VideoProcessingJob,
        job_id=job_id,
        visitor_id=request.visitor_id,
    )
    response = HttpResponse("\ufeff", content_type="text/csv; charset=utf-8")
    response["Content-Disposition"] = (
        f'attachment; filename="smart-vision-video-{job.job_id}.csv"'
    )
    writer = csv.writer(response)
    writer.writerow(["Metric", "Value"])
    writer.writerow(["Job ID", job.job_id])
    writer.writerow(["Filename", job.original_filename])
    writer.writerow(["Status", job.get_status_display()])
    writer.writerow(["Resolution", f"{job.width}x{job.height}"])
    writer.writerow(["Source FPS", f"{job.source_fps:.2f}"])
    writer.writerow(["Processed FPS", f"{job.processed_fps:.2f}"])
    writer.writerow(["Duration (s)", f"{job.duration_seconds:.2f}"])
    writer.writerow(["Total frames", job.total_frames])
    writer.writerow(["Maximum faces", job.max_faces])
    writer.writerow(["Total face detections", job.total_face_detections])
    writer.writerow(["Processing time (s)", f"{job.processing_time_seconds:.2f}"])
    writer.writerow(["Model", job.model_used])
    writer.writerow([])
    writer.writerow(["Frame", "Track ID", "X", "Y", "Width", "Height", "Confidence", "Eyes", "Smiles"])
    for res in job.results.all().iterator():
        writer.writerow(
            [
                res.frame_index,
                res.track_id,
                res.bbox_x,
                res.bbox_y,
                res.bbox_w,
                res.bbox_h,
                f"{res.confidence:.4f}" if res.confidence is not None else "N/A",
                res.eye_count,
                res.smile_count,
            ]
        )
    return response


@require_POST
def save_video_job_to_gallery(request, job_id):
    job = get_object_or_404(
        VideoProcessingJob.objects.select_related("visitor", "session"),
        job_id=job_id,
        visitor_id=request.visitor_id,
    )
    abs_path = _safe_media_path(job.output_path)
    if (
        job.status != VideoProcessingJob.Status.COMPLETED
        or abs_path is None
        or not abs_path.is_file()
    ):
        return JsonResponse(
            {"error": "Processed video is not available to save."},
            status=400,
        )
    if job.is_saved:
        existing = job.session.recordings.first()
        if existing:
            return JsonResponse(
                {
                    "id": existing.pk,
                    "url": f"/detect/recordings/{existing.pk}/",
                    "already_saved": True,
                }
            )

    duration = max(1, int(round(job.duration_seconds or 1)))
    with abs_path.open("rb") as source:
        recording = SavedRecording(
            visitor=job.visitor,
            session=job.session,
            duration_seconds=duration,
            source_mode=SavedRecording.SourceMode.VIDEO,
            title=job.original_filename[:160],
            faces_detected=job.max_faces,
        )
        recording.video.save(
            f"video-{job.job_id}.mp4",
            File(source),
            save=False,
        )
    recording.full_clean()
    recording.save()
    recording.video.close()

    job.is_saved = True
    job.save(update_fields=["is_saved"])
    return JsonResponse(
        {
            "id": recording.pk,
            "url": f"/detect/recordings/{recording.pk}/",
        },
        status=201,
    )


@require_POST
def clear_video_job(request, job_id):
    job = get_object_or_404(
        VideoProcessingJob,
        job_id=job_id,
        visitor_id=request.visitor_id,
    )
    if job.is_terminal:
        _remove_temp_file(job.input_path)
        _remove_temp_file(job.output_path)
        job.input_path = ""
        job.output_path = ""
        job.save(update_fields=["input_path", "output_path"])
    return JsonResponse({"status": "cleared"})


def history(request):
    filter_form = SessionHistoryFilterForm(request.GET)
    if not filter_form.is_valid():
        response = render(
            request,
            "detection/history.html",
            {
                "sessions": DetectionSession.objects.none(),
                "filter_form": filter_form,
            },
        )
        response.status_code = 400
        return response

    sessions = filtered_history_queryset(
        request.visitor_id,
        filter_form.cleaned_data,
    )
    totals = sessions.aggregate(
        session_count=Count("pk"),
        face_detections=Sum("total_face_detections"),
        average_fps=Avg("average_fps"),
    )
    page_obj = Paginator(sessions, SESSION_HISTORY_PAGE_SIZE).get_page(
        request.GET.get("page")
    )
    return render(
        request,
        "detection/history.html",
        {
            "sessions": page_obj.object_list,
            "page_obj": page_obj,
            "filter_form": filter_form,
            "range_summary": {
                "session_count": totals["session_count"],
                "face_detections": totals["face_detections"] or 0,
                "average_fps": totals["average_fps"] or 0,
            },
        },
    )


def export_history_csv(request):
    filter_form = SessionHistoryFilterForm(request.GET)
    if not filter_form.is_valid():
        return HttpResponseBadRequest("Invalid session history filters.")

    sessions = filtered_history_queryset(
        request.visitor_id,
        filter_form.cleaned_data,
    )
    response = HttpResponse("\ufeff", content_type="text/csv; charset=utf-8")
    response["Content-Disposition"] = (
        'attachment; filename="smart-vision-session-history.csv"'
    )
    writer = csv.writer(response)
    writer.writerow(
        [
            "Session ID",
            "Mode",
            "Model",
            "Started",
            "Ended",
            "Status",
            "Frames processed",
            "Total face detections",
            "Maximum faces in one frame",
            "Frames with eye detections",
            "Frames with smile-pattern detections",
            "Average FPS",
        ]
    )
    for session in sessions.iterator():
        writer.writerow(
            [
                session.session_id,
                session.get_mode_display(),
                session.model_name,
                session.started_at.isoformat(),
                session.ended_at.isoformat() if session.ended_at else "",
                session.get_status_display(),
                session.total_frames,
                session.total_face_detections,
                session.max_faces,
                session.eye_detection_frames,
                session.smile_detection_frames,
                f"{session.average_fps:.2f}",
            ]
        )
    return response


def export_history_json(request):
    filter_form = SessionHistoryFilterForm(request.GET)
    if not filter_form.is_valid():
        return HttpResponseBadRequest("Invalid session history filters.")

    sessions = filtered_history_queryset(
        request.visitor_id,
        filter_form.cleaned_data,
    )
    response = JsonResponse(
        history_payload(sessions),
        json_dumps_params={"indent": 2},
    )
    response["Content-Disposition"] = (
        'attachment; filename="smart-vision-session-history.json"'
    )
    return response


def session_detail(request, session_id):
    session = get_object_or_404(
        visitor_sessions(request.visitor_id),
        session_id=session_id,
    )
    records_page = Paginator(
        session.records.all(),
        SESSION_SAMPLE_PAGE_SIZE,
    ).get_page(request.GET.get("records_page"))
    results_page = Paginator(
        session.detection_results.all(),
        SESSION_SAMPLE_PAGE_SIZE,
    ).get_page(request.GET.get("results_page"))
    return render(
        request,
        "detection/session_detail.html",
        {
            "session": session,
            "records": records_page.object_list,
            "records_page": records_page,
            "detection_results": results_page.object_list,
            "results_page": results_page,
            "image_record": session.image_records.first(),
            "video_job": session.video_jobs.first(),
            "screenshots": session.screenshots.all(),
            "recordings": session.recordings.all(),
        },
    )


def export_session_csv(request, session_id):
    session = get_object_or_404(
        visitor_sessions(request.visitor_id),
        session_id=session_id,
    )
    response = HttpResponse("\ufeff", content_type="text/csv; charset=utf-8")
    response["Content-Disposition"] = (
        f'attachment; filename="smart-vision-{session.session_id}.csv"'
    )
    writer = csv.writer(response)
    writer.writerow(["Metric", "Value"])
    writer.writerow(["Session ID", session.session_id])
    writer.writerow(["Mode", session.get_mode_display()])
    writer.writerow(["Model", session.model_name])
    writer.writerow(["Started", session.started_at.isoformat()])
    writer.writerow([
        "Ended",
        session.ended_at.isoformat() if session.ended_at else "",
    ])
    writer.writerow(["Status", session.get_status_display()])
    writer.writerow(["Frames processed", session.total_frames])
    writer.writerow(["Maximum faces in one frame", session.max_faces])
    writer.writerow(["Total face detections", session.total_face_detections])
    writer.writerow(["Frames with eye detections", session.eye_detection_frames])
    writer.writerow([
        "Frames with smile-pattern detections",
        session.smile_detection_frames,
    ])
    writer.writerow(["Average FPS", f"{session.average_fps:.2f}"])
    writer.writerow([])
    writer.writerow(["Sample time", "Faces", "Eyes", "Smiles"])
    for record in session.records.all():
        writer.writerow([
            record.timestamp.isoformat(),
            record.face_count,
            record.eye_count,
            record.smile_count,
        ])
    return response


def export_session_json(request, session_id):
    session = get_object_or_404(
        visitor_sessions(request.visitor_id).prefetch_related(
            "records",
            "detection_results",
        ),
        session_id=session_id,
    )
    response = JsonResponse(
        session_payload(session),
        json_dumps_params={"indent": 2},
    )
    response["Content-Disposition"] = (
        f'attachment; filename="smart-vision-{session.session_id}.json"'
    )
    return response


def gallery(request):
    visitor = VisitorIdentity.objects.filter(pk=request.visitor_id).first()
    instance = visitor or VisitorIdentity(visitor_id=request.visitor_id)
    if request.method == "POST":
        retention_form = VisitorRetentionForm(request.POST, instance=instance)
        if retention_form.is_valid():
            retention_form.save()
            messages.success(request, "Your media-retention preference was saved.")
            return redirect("detection:gallery")
    else:
        retention_form = VisitorRetentionForm(instance=instance)

    filter_form = GalleryFilterForm(request.GET)
    screenshots_qs = SavedScreenshot.objects.filter(
        visitor_id=request.visitor_id,
        user__isnull=True,
    ).select_related("session")
    recordings_qs = SavedRecording.objects.filter(
        visitor_id=request.visitor_id,
        user__isnull=True,
    ).select_related("session")

    if filter_form.is_valid():
        cd = filter_form.cleaned_data
        if cd.get("q"):
            q = cd["q"].strip()
            screenshots_qs = screenshots_qs.filter(
                Q(title__icontains=q) | Q(source_mode__icontains=q)
            )
            recordings_qs = recordings_qs.filter(
                Q(title__icontains=q) | Q(source_mode__icontains=q)
            )
        if cd.get("start_date"):
            screenshots_qs = screenshots_qs.filter(
                created_at__date__gte=cd["start_date"]
            )
            recordings_qs = recordings_qs.filter(
                created_at__date__gte=cd["start_date"]
            )
        if cd.get("end_date"):
            screenshots_qs = screenshots_qs.filter(
                created_at__date__lte=cd["end_date"]
            )
            recordings_qs = recordings_qs.filter(
                created_at__date__lte=cd["end_date"]
            )
        source_mode = cd.get("source_mode")
        if source_mode == "live":
            screenshots_qs = screenshots_qs.filter(source_mode="live")
            recordings_qs = recordings_qs.filter(source_mode="live")
        elif source_mode == "image":
            screenshots_qs = screenshots_qs.filter(source_mode="image")
            recordings_qs = recordings_qs.none()
        elif source_mode == "video":
            screenshots_qs = screenshots_qs.none()
            recordings_qs = recordings_qs.filter(source_mode="video")

    screenshots_page = Paginator(screenshots_qs, GALLERY_PAGE_SIZE).get_page(
        request.GET.get("screenshots_page")
    )
    recordings_page = Paginator(recordings_qs, GALLERY_PAGE_SIZE).get_page(
        request.GET.get("recordings_page")
    )
    return render(
        request,
        "detection/gallery.html",
        {
            "screenshots": screenshots_page.object_list,
            "screenshots_page": screenshots_page,
            "recordings": recordings_page.object_list,
            "recordings_page": recordings_page,
            "retention_form": retention_form,
            "filter_form": filter_form,
        },
    )


def private_media_response(file_object, content_type):
    response = FileResponse(file_object, content_type=content_type)
    response["Cache-Control"] = "private, no-store, max-age=0"
    response["X-Content-Type-Options"] = "nosniff"
    response["Cross-Origin-Resource-Policy"] = "same-origin"
    return response


RANGE_HEADER_RE = re.compile(r"^bytes=(\d*)-(\d*)$")


def _range_chunk_iterator(file_object, start, length, chunk_size=65536):
    try:
        file_object.seek(start)
        remaining = length
        while remaining > 0:
            data = file_object.read(min(chunk_size, remaining))
            if not data:
                break
            remaining -= len(data)
            yield data
    finally:
        file_object.close()


def range_media_response(request, file_object, content_type):
    """Serve private video streams with HTTP 206 byte-range support for seeking."""
    range_header = request.META.get("HTTP_RANGE", "").strip()
    if not range_header:
        response = private_media_response(file_object, content_type=content_type)
        response["Accept-Ranges"] = "bytes"
        return response

    file_object.seek(0, os.SEEK_END)
    file_size = file_object.tell()
    match = RANGE_HEADER_RE.match(range_header)
    if not match or file_size == 0:
        file_object.close()
        invalid = HttpResponse(status=416)
        invalid["Content-Range"] = f"bytes */{file_size}"
        return invalid

    start_str, end_str = match.groups()
    if not start_str and not end_str:
        file_object.close()
        invalid = HttpResponse(status=416)
        invalid["Content-Range"] = f"bytes */{file_size}"
        return invalid

    if start_str:
        start = int(start_str)
        end = int(end_str) if end_str else file_size - 1
    else:
        suffix_len = int(end_str)
        if suffix_len <= 0:
            file_object.close()
            invalid = HttpResponse(status=416)
            invalid["Content-Range"] = f"bytes */{file_size}"
            return invalid
        start = max(0, file_size - suffix_len)
        end = file_size - 1

    if start >= file_size or end < start:
        file_object.close()
        invalid = HttpResponse(status=416)
        invalid["Content-Range"] = f"bytes */{file_size}"
        return invalid

    end = min(end, file_size - 1)
    length = end - start + 1
    from django.http import StreamingHttpResponse

    response = StreamingHttpResponse(
        _range_chunk_iterator(file_object, start, length),
        status=206,
        content_type=content_type,
    )
    response["Content-Length"] = str(length)
    response["Content-Range"] = f"bytes {start}-{end}/{file_size}"
    response["Accept-Ranges"] = "bytes"
    response["Cache-Control"] = "private, no-store, max-age=0"
    response["X-Content-Type-Options"] = "nosniff"
    response["Cross-Origin-Resource-Policy"] = "same-origin"
    return response


@require_POST
def delete_session(request, session_id):
    session = get_object_or_404(
        visitor_sessions(request.visitor_id),
        session_id=session_id,
    )
    if session.status == DetectionSession.Status.ACTIVE:
        messages.error(request, "Stop the live session before deleting it.")
        return redirect("detection:session_detail", session_id=session_id)
    session.delete()
    messages.success(request, "Session and its saved media were deleted.")
    return redirect("detection:history")


@csrf_protect
async def webrtc_offer(request):
    if request.method != "POST":
        return HttpResponseNotAllowed(["POST"])
    if "wsgi.version" in request.META:
        logger.warning("Rejected WebRTC offer on WSGI server; ASGI is required.")
        return JsonResponse(
            {
                "error": (
                    "Live WebRTC detection requires an ASGI server "
                    "(uvicorn config.asgi:application). "
                    "Stop manage.py runserver and start with Uvicorn."
                )
            },
            status=503,
        )
    if len(request.body) > MAX_SIGNALING_BYTES:
        return JsonResponse({"error": "Signaling request is too large."}, status=413)

    try:
        payload = json.loads(request.body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return JsonResponse({"error": "Invalid signaling request."}, status=400)
    sdp = payload.get("sdp") if isinstance(payload, dict) else None
    description_type = payload.get("type") if isinstance(payload, dict) else None
    if (
        not isinstance(sdp, str)
        or not sdp
        or len(sdp) > MAX_SIGNALING_BYTES
        or description_type != "offer"
    ):
        return JsonResponse({"error": "A valid WebRTC offer is required."}, status=400)

    preferred_model = (
        payload.get("model_name")
        if isinstance(payload.get("model_name"), str)
        and payload.get("model_name").lower() in {"yunet", "haar"}
        else settings.DEFAULT_DETECTOR_MODEL
    )

    try:
        rtc_configuration, _ = new_ice_configuration()
    except ImproperlyConfigured:
        logger.exception("WebRTC ICE settings are invalid.")
        return JsonResponse(
            {"error": "The WebRTC connection is not configured on this server."},
            status=503,
        )

    visitor_id = request.visitor_id
    reservation = await reserve_session_slot(str(visitor_id))
    if reservation is None:
        return JsonResponse(
            {"error": "The server is at its live-session capacity."},
            status=429,
        )

    database_session = None
    try:
        processor = await asyncio.to_thread(
            VisionFrameProcessor,
            model_name=preferred_model,
        )
        visitor, _ = await sync_to_async(
            VisitorIdentity.objects.get_or_create,
            thread_sensitive=True,
        )(visitor_id=visitor_id)
        database_session = await sync_to_async(
            DetectionSession.objects.create,
            thread_sensitive=True,
        )(
            visitor=visitor,
            mode=DetectionSession.Mode.LIVE,
            model_name=processor.active_model,
        )
        peer = RTCPeerConnection(rtc_configuration)
    except (RuntimeError, OSError, cv2.error, DatabaseError):
        release_session_reservation(reservation)
        if database_session is not None:
            await sync_to_async(finalize_session, thread_sensitive=True)(
                database_session.pk,
                {
                    "total_frames": 0,
                    "max_faces": 0,
                    "total_face_detections": 0,
                    "eye_detection_frames": 0,
                    "smile_detection_frames": 0,
                    "average_fps": 0.0,
                },
                DetectionSession.Status.FAILED,
            )
        logger.exception("Could not initialize the Smart Vision video session.")
        return JsonResponse(
            {"error": "The video session could not be initialized."},
            status=503,
        )

    session = WebRTCSession(
        database_session.pk,
        database_session.session_id,
        str(visitor_id),
        peer,
        processor,
    )
    session.options.model_name = processor.active_model
    activate_session(reservation, session)

    @peer.on("track")
    def on_track(track):
        session.add_remote_track(track)

    @peer.on("datachannel")
    def on_datachannel(channel):
        session.options.data_channel = channel

        @channel.on("message")
        def on_message(message):
            if not isinstance(message, (str, bytes)) or len(message) > 4096:
                logger.warning(
                    "Oversized WebRTC control message for session %s",
                    session.session_uuid,
                )
                channel.close()
                return
            try:
                control = json.loads(message)
            except (json.JSONDecodeError, UnicodeDecodeError):
                logger.warning(
                    "Invalid WebRTC control message for session %s",
                    session.session_uuid,
                )
                return
            try:
                updated = session.options.update(control, processor=session.processor)
            except (RuntimeError, ValueError, cv2.error):
                logger.exception(
                    "Could not apply WebRTC control message for session %s",
                    session.session_uuid,
                )
                return
            if not updated:
                logger.warning(
                    "Unsupported WebRTC control message for session %s",
                    session.session_uuid,
                )

    @peer.on("connectionstatechange")
    async def on_connection_state_change():
        if peer.connectionState == "failed":
            await session.close(DetectionSession.Status.FAILED)
        elif peer.connectionState == "closed" and not session._closed:
            await session.close()
        elif peer.connectionState == "disconnected":
            asyncio.create_task(close_if_still_disconnected(session))

    try:
        await peer.setRemoteDescription(
            RTCSessionDescription(sdp=sdp, type=description_type)
        )
        if session.track is None:
            await session.close(DetectionSession.Status.FAILED)
            return JsonResponse(
                {"error": "The WebRTC offer did not include a video track."},
                status=400,
            )
        answer = await peer.createAnswer()
        await peer.setLocalDescription(answer)
        await wait_for_ice_gathering(peer)
    except (InvalidAccessError, InvalidStateError, ValueError, RuntimeError, OSError):
        logger.exception(
            "WebRTC negotiation failed for session %s",
            session.session_uuid,
        )
        await session.close(DetectionSession.Status.FAILED)
        return JsonResponse(
            {"error": "Could not establish the video connection."},
            status=400,
        )

    return JsonResponse(
        {
            "sdp": peer.localDescription.sdp,
            "type": peer.localDescription.type,
            "session_id": session.session_uuid,
            "model_used": processor.active_model,
        }
    )


async def close_if_still_disconnected(session):
    await asyncio.sleep(10)
    if session.peer.connectionState == "disconnected":
        await session.close(DetectionSession.Status.FAILED)


@csrf_protect
async def close_session(request, session_id):
    if request.method != "POST":
        return HttpResponseNotAllowed(["POST"])
    session = await sync_to_async(
        lambda: get_object_or_404(
            visitor_sessions(request.visitor_id),
            session_id=session_id,
        ),
        thread_sensitive=True,
    )()

    live_session = active_sessions.get(str(session_id))
    if live_session is not None:
        await live_session.close()
    else:
        await sync_to_async(finalize_session, thread_sensitive=True)(
            session.pk,
            {
                "total_frames": session.total_frames,
                "max_faces": session.max_faces,
                "total_face_detections": session.total_face_detections,
                "eye_detection_frames": session.eye_detection_frames,
                "smile_detection_frames": session.smile_detection_frames,
                "average_fps": session.average_fps,
            },
            DetectionSession.Status.COMPLETED,
        )
    return JsonResponse({"status": "closed"})


@require_POST
def upload_screenshot(request):
    form = ScreenshotUploadForm(request.POST, request.FILES)
    if not form.is_valid():
        return JsonResponse({"errors": form.errors.get_json_data()}, status=400)
    session = get_object_or_404(
        visitor_sessions(request.visitor_id),
        session_id=form.cleaned_data["session_id"],
    )
    screenshot = SavedScreenshot(
        visitor=session.visitor,
        session=session,
        image=form.cleaned_data["image"],
        source_mode=SavedScreenshot.SourceMode.LIVE,
        title=(form.cleaned_data.get("title") or "")[:160],
        faces_detected=form.cleaned_data.get("faces_detected") or 0,
    )
    try:
        screenshot.full_clean()
        screenshot.save()
    except ValidationError as exc:
        return JsonResponse({"errors": exc.message_dict}, status=400)
    return JsonResponse(
        {"id": screenshot.pk, "url": f"/detect/screenshots/{screenshot.pk}/"},
        status=201,
    )


@require_POST
def upload_recording(request):
    form = RecordingUploadForm(request.POST, request.FILES)
    if not form.is_valid():
        return JsonResponse({"errors": form.errors.get_json_data()}, status=400)
    session = get_object_or_404(
        visitor_sessions(request.visitor_id),
        session_id=form.cleaned_data["session_id"],
    )
    recording = SavedRecording(
        visitor=session.visitor,
        session=session,
        video=form.cleaned_data["video"],
        duration_seconds=form.cleaned_data["duration_seconds"],
        source_mode=SavedRecording.SourceMode.LIVE,
        title=(form.cleaned_data.get("title") or "")[:160],
        faces_detected=form.cleaned_data.get("faces_detected") or 0,
    )
    try:
        recording.full_clean()
        recording.save()
    except ValidationError as exc:
        return JsonResponse({"errors": exc.message_dict}, status=400)
    return JsonResponse(
        {"id": recording.pk, "url": f"/detect/recordings/{recording.pk}/"},
        status=201,
    )


def screenshot_file(request, pk):
    screenshot = get_object_or_404(
        SavedScreenshot.objects.select_related("visitor"),
        pk=pk,
        visitor_id=request.visitor_id,
        user__isnull=True,
    )
    return private_media_response(
        screenshot.image.open("rb"),
        content_type=(
            mimetypes.guess_type(screenshot.image.name)[0] or "application/octet-stream"
        ),
    )


def recording_file(request, pk):
    recording = get_object_or_404(
        SavedRecording.objects.select_related("visitor"),
        pk=pk,
        visitor_id=request.visitor_id,
        user__isnull=True,
    )
    response = range_media_response(
        request,
        recording.video.open("rb"),
        content_type=(
            mimetypes.guess_type(recording.video.name)[0] or "application/octet-stream"
        ),
    )
    response["Content-Disposition"] = (
        f'inline; filename="{Path(recording.video.name).name}"'
    )
    return response


@require_POST
def delete_screenshot(request, pk):
    screenshot = get_object_or_404(
        SavedScreenshot,
        pk=pk,
        visitor_id=request.visitor_id,
        user__isnull=True,
    )
    session_id = screenshot.session.session_id
    screenshot.delete()
    messages.success(request, "Screenshot deleted.")
    next_url = request.POST.get("next")
    if next_url == "gallery":
        return redirect("detection:gallery")
    return redirect("detection:session_detail", session_id=session_id)


@require_POST
def delete_recording(request, pk):
    recording = get_object_or_404(
        SavedRecording,
        pk=pk,
        visitor_id=request.visitor_id,
        user__isnull=True,
    )
    session_id = recording.session.session_id
    recording.delete()
    messages.success(request, "Recording deleted.")
    next_url = request.POST.get("next")
    if next_url == "gallery":
        return redirect("detection:gallery")
    return redirect("detection:session_detail", session_id=session_id)
