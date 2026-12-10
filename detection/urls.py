from django.urls import path

from . import views

app_name = "detection"

urlpatterns = [
    path("live/", views.live, name="live"),
    path("image/", views.image_workspace, name="image"),
    path("video/", views.video_workspace, name="video"),
    path("gallery/", views.gallery, name="gallery"),
    path("sessions/", views.history, name="history"),
    path(
        "sessions/export.csv",
        views.export_history_csv,
        name="export_history_csv",
    ),
    path(
        "sessions/export.json",
        views.export_history_json,
        name="export_history_json",
    ),
    path("sessions/<uuid:session_id>/", views.session_detail, name="session_detail"),
    path(
        "sessions/<uuid:session_id>/export.csv",
        views.export_session_csv,
        name="export_session_csv",
    ),
    path(
        "sessions/<uuid:session_id>/export.json",
        views.export_session_json,
        name="export_session_json",
    ),
    path(
        "sessions/<uuid:session_id>/delete/",
        views.delete_session,
        name="delete_session",
    ),
    path("api/webrtc/offer/", views.webrtc_offer, name="webrtc_offer"),
    path(
        "api/sessions/<uuid:session_id>/close/",
        views.close_session,
        name="close_session",
    ),
    path("api/images/detect/", views.detect_image_api, name="detect_image_api"),
    path(
        "api/images/<uuid:record_id>/result/",
        views.image_result_file,
        name="image_result_file",
    ),
    path(
        "api/images/<uuid:record_id>/download/",
        views.image_download_file,
        name="image_download_file",
    ),
    path(
        "api/images/<uuid:record_id>/export.csv",
        views.export_image_csv,
        name="export_image_csv",
    ),
    path(
        "api/images/<uuid:record_id>/save/",
        views.save_image_to_gallery,
        name="save_image_to_gallery",
    ),
    path(
        "api/images/<uuid:record_id>/clear/",
        views.clear_image_temp,
        name="clear_image_temp",
    ),
    path("api/videos/jobs/", views.create_video_job, name="create_video_job"),
    path(
        "api/videos/jobs/<uuid:job_id>/status/",
        views.video_job_status,
        name="video_job_status",
    ),
    path(
        "api/videos/jobs/<uuid:job_id>/pause/",
        views.pause_video_job,
        name="pause_video_job",
    ),
    path(
        "api/videos/jobs/<uuid:job_id>/resume/",
        views.resume_video_job,
        name="resume_video_job",
    ),
    path(
        "api/videos/jobs/<uuid:job_id>/cancel/",
        views.cancel_video_job,
        name="cancel_video_job",
    ),
    path(
        "api/videos/jobs/<uuid:job_id>/result/",
        views.video_job_result,
        name="video_job_result",
    ),
    path(
        "api/videos/jobs/<uuid:job_id>/download/",
        views.video_job_download,
        name="video_job_download",
    ),
    path(
        "api/videos/jobs/<uuid:job_id>/export.csv",
        views.export_video_job_csv,
        name="export_video_job_csv",
    ),
    path(
        "api/videos/jobs/<uuid:job_id>/save/",
        views.save_video_job_to_gallery,
        name="save_video_job_to_gallery",
    ),
    path(
        "api/videos/jobs/<uuid:job_id>/clear/",
        views.clear_video_job,
        name="clear_video_job",
    ),
    path("api/screenshots/", views.upload_screenshot, name="upload_screenshot"),
    path("api/recordings/", views.upload_recording, name="upload_recording"),
    path("screenshots/<int:pk>/", views.screenshot_file, name="screenshot_file"),
    path("recordings/<int:pk>/", views.recording_file, name="recording_file"),
    path(
        "screenshots/<int:pk>/delete/",
        views.delete_screenshot,
        name="delete_screenshot",
    ),
    path(
        "recordings/<int:pk>/delete/",
        views.delete_recording,
        name="delete_recording",
    ),
]
