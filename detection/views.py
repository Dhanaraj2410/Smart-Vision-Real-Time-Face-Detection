import asyncio
import csv
import json
import logging
import mimetypes
from pathlib import Path

import cv2
from aiortc import RTCPeerConnection, RTCSessionDescription
from asgiref.sync import sync_to_async
from django.conf import settings
from django.contrib import messages
from django.core.exceptions import ImproperlyConfigured, ValidationError
from django.core.paginator import Paginator
from django.db import DatabaseError
from django.db.models import Avg, Count, Sum
from django.http import (
    FileResponse,
    HttpResponse,
    HttpResponseBadRequest,
    HttpResponseNotAllowed,
    JsonResponse,
)
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.csrf import csrf_protect
from django.views.decorators.http import require_POST

from .forms import (
    RecordingUploadForm,
    ScreenshotUploadForm,
    SessionHistoryFilterForm,
    VisitorRetentionForm,
)
from .ice import new_ice_configuration
from .models import (
    DetectionSession,
    SavedRecording,
    SavedScreenshot,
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

logger = logging.getLogger(__name__)
MAX_SIGNALING_BYTES = 1024 * 1024
SESSION_HISTORY_PAGE_SIZE = 25
GALLERY_PAGE_SIZE = 12
SESSION_SAMPLE_PAGE_SIZE = 50
ICE_GATHERING_TIMEOUT = 20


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
    return render(
        request,
        "detection/live.html",
        {
            "browser_ice_servers": browser_ice_servers,
            "max_recording_bytes": settings.MAX_UPLOAD_SIZE,
            "ice_error": ice_error,
        },
    )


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


def session_detail(request, session_id):
    session = get_object_or_404(
        visitor_sessions(request.visitor_id),
        session_id=session_id,
    )
    records_page = Paginator(
        session.records.all(),
        SESSION_SAMPLE_PAGE_SIZE,
    ).get_page(request.GET.get("records_page"))
    return render(
        request,
        "detection/session_detail.html",
        {
            "session": session,
            "records": records_page.object_list,
            "records_page": records_page,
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

    screenshots_page = Paginator(
        SavedScreenshot.objects.filter(
            visitor_id=request.visitor_id,
            user__isnull=True,
        ).select_related("session"),
        GALLERY_PAGE_SIZE,
    ).get_page(request.GET.get("screenshots_page"))
    recordings_page = Paginator(
        SavedRecording.objects.filter(
            visitor_id=request.visitor_id,
            user__isnull=True,
        ).select_related("session"),
        GALLERY_PAGE_SIZE,
    ).get_page(request.GET.get("recordings_page"))
    return render(
        request,
        "detection/gallery.html",
        {
            "screenshots": screenshots_page.object_list,
            "screenshots_page": screenshots_page,
            "recordings": recordings_page.object_list,
            "recordings_page": recordings_page,
            "retention_form": retention_form,
        },
    )


def private_media_response(file_object, content_type):
    response = FileResponse(file_object, content_type=content_type)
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
        processor = await asyncio.to_thread(VisionFrameProcessor)
        visitor, _ = await sync_to_async(
            VisitorIdentity.objects.get_or_create,
            thread_sensitive=True,
        )(visitor_id=visitor_id)
        database_session = await sync_to_async(
            DetectionSession.objects.create,
            thread_sensitive=True,
        )(visitor=visitor)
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
    activate_session(reservation, session)

    @peer.on("track")
    def on_track(track):
        session.add_remote_track(track)

    @peer.on("datachannel")
    def on_datachannel(channel):
        session.options.data_channel = channel

        @channel.on("message")
        def on_message(message):
            if len(message) > 4096:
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
            if not session.options.update(control):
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
    except (ValueError, RuntimeError, OSError):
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
    response = private_media_response(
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
    return redirect("detection:session_detail", session_id=session_id)
