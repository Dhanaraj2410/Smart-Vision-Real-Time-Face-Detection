from django.urls import path

from . import views

app_name = "detection"

urlpatterns = [
    path("live/", views.live, name="live"),
    path("gallery/", views.gallery, name="gallery"),
    path("sessions/", views.history, name="history"),
    path(
        "sessions/export.csv",
        views.export_history_csv,
        name="export_history_csv",
    ),
    path("sessions/<uuid:session_id>/", views.session_detail, name="session_detail"),
    path(
        "sessions/<uuid:session_id>/export.csv",
        views.export_session_csv,
        name="export_session_csv",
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
