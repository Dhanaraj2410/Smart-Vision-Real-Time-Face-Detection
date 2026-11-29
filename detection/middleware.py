import logging
import uuid

from django.conf import settings
from django.core.signing import BadSignature
from django.db import DatabaseError
from django.http import JsonResponse
from django.shortcuts import render

logger = logging.getLogger(__name__)


class VisitorIdentityMiddleware:
    cookie_salt = "smart-vision.visitor-identity"

    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        if request.path_info == "/admin" or request.path_info.startswith("/admin/"):
            return self.get_response(request)

        raw_visitor_id = request.get_signed_cookie(
            settings.VISITOR_COOKIE_NAME,
            default=None,
            salt=self.cookie_salt,
        )
        try:
            request.visitor_id = uuid.UUID(raw_visitor_id)
            set_cookie = False
        except (BadSignature, TypeError, ValueError):
            request.visitor_id = uuid.uuid4()
            set_cookie = True

        response = self.get_response(request)
        if set_cookie:
            response.set_signed_cookie(
                settings.VISITOR_COOKIE_NAME,
                str(request.visitor_id),
                salt=self.cookie_salt,
                max_age=settings.VISITOR_COOKIE_AGE,
                httponly=True,
                secure=settings.VISITOR_COOKIE_SECURE,
                samesite="Lax",
            )
        return response


class DatabaseErrorHandlerMiddleware:
    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        return self.get_response(request)

    def process_exception(self, request, exception):
        if not isinstance(exception, DatabaseError):
            return None

        logger.error(
            "Database request failed for %s",
            request.path,
            exc_info=(type(exception), exception, exception.__traceback__),
        )
        message = (
            "Smart Vision could not reach its database. "
            "Please try again shortly."
        )
        if request.path.startswith("/detect/api/"):
            return JsonResponse({"error": message}, status=503)
        return render(request, "errors/503.html", status=503)
