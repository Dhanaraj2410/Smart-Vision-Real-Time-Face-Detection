from django.contrib import admin
from django.http import JsonResponse
from django.urls import include, path

from dashboard.views import server_error


handler500 = server_error


def health_check(request):
    return JsonResponse({"status": "ok"})


urlpatterns = [
    path("admin/", admin.site.urls),
    path("", include("dashboard.urls")),
    path("detect/", include("detection.urls")),
    path("healthz/", health_check, name="health_check"),
]
