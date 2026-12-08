import logging
from pathlib import Path
import tempfile

from django.conf import settings
from django.contrib import admin
from django.db import DatabaseError, connections
from django.http import JsonResponse
from django.urls import include, path
from django.views.decorators.http import require_GET

from dashboard.views import server_error


handler500 = server_error
logger = logging.getLogger(__name__)


@require_GET
def health_check(request):
    return JsonResponse({"status": "ok"})


@require_GET
def readiness_check(request):
    try:
        with connections["default"].cursor() as cursor:
            cursor.execute("SELECT 1")
    except DatabaseError:
        logger.exception("Readiness check could not reach the database.")
        return JsonResponse({"status": "unavailable"}, status=503)

    try:
        media_root = Path(settings.MEDIA_ROOT)
        media_root.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=media_root, prefix=".readyz-", delete=True):
            pass
    except OSError:
        logger.exception("Readiness check could not write to MEDIA_ROOT.")
        return JsonResponse({"status": "unavailable"}, status=503)

    return JsonResponse({"status": "ok"})


urlpatterns = [
    path("admin/", admin.site.urls),
    path("", include("dashboard.urls")),
    path("detect/", include("detection.urls")),
    path("healthz/", health_check, name="health_check"),
    path("readyz/", readiness_check, name="readiness_check"),
]