import os
from datetime import timedelta
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def env_bool(name, default=False):
    value = os.getenv(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise RuntimeError(f"{name} must be a boolean value.")


DEBUG = env_bool("DEBUG", True)
SECRET_KEY = os.getenv("SECRET_KEY")
if not SECRET_KEY:
    if not DEBUG:
        raise RuntimeError("SECRET_KEY must be configured outside debug mode.")
    SECRET_KEY = "development-only-" + os.urandom(32).hex()

ALLOWED_HOSTS = [
    host.strip()
    for host in os.getenv("ALLOWED_HOSTS", "localhost,127.0.0.1").split(",")
    if host.strip()
]
CSRF_TRUSTED_ORIGINS = [
    origin.strip()
    for origin in os.getenv("CSRF_TRUSTED_ORIGINS", "").split(",")
    if origin.strip()
]

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "axes",
    "accounts.apps.AccountsConfig",
    "dashboard.apps.DashboardConfig",
    "detection.apps.DetectionConfig",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "whitenoise.middleware.WhiteNoiseMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "detection.middleware.VisitorIdentityMiddleware",
    "detection.middleware.DatabaseErrorHandlerMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
    "axes.middleware.AxesMiddleware",
]

ROOT_URLCONF = "config.urls"
ASGI_APPLICATION = "config.asgi.application"
WSGI_APPLICATION = "config.wsgi.application"
AUTHENTICATION_BACKENDS = [
    "axes.backends.AxesStandaloneBackend",
    "django.contrib.auth.backends.ModelBackend",
]
AXES_FAILURE_LIMIT = 5
AXES_COOLOFF_TIME = timedelta(minutes=15)
AXES_LOCKOUT_PARAMETERS = ["username", "ip_address"]
AXES_RESET_ON_SUCCESS = True

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [BASE_DIR / "templates"],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.debug",
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

db_name = os.getenv("DB_NAME")
if db_name:
    DATABASES = {
        "default": {
            "ENGINE": "django.db.backends.mysql",
            "NAME": db_name,
            "USER": os.getenv("DB_USER", ""),
            "PASSWORD": os.getenv("DB_PASSWORD", ""),
            "HOST": os.getenv("DB_HOST", "localhost"),
            "PORT": os.getenv("DB_PORT", "3306"),
            "OPTIONS": {
                "charset": "utf8mb4",
                "connect_timeout": 10,
            },
            "CONN_MAX_AGE": int(os.getenv("DB_CONN_MAX_AGE", "60")),
        }
    }
elif DEBUG:
    DATABASES = {
        "default": {
            "ENGINE": "django.db.backends.sqlite3",
            "NAME": BASE_DIR / "db.sqlite3",
        }
    }
else:
    raise RuntimeError(
        "DB_NAME is required in production; configure the MySQL environment."
    )

AUTH_PASSWORD_VALIDATORS = [
    {
        "NAME": (
            "django.contrib.auth.password_validation."
            "UserAttributeSimilarityValidator"
        ),
    },
    {
        "NAME": (
            "django.contrib.auth.password_validation.MinimumLengthValidator"
        ),
        "OPTIONS": {"min_length": 10},
    },
    {
        "NAME": "django.contrib.auth.password_validation.CommonPasswordValidator",
    },
    {
        "NAME": (
            "django.contrib.auth.password_validation."
            "NumericPasswordValidator"
        ),
    },
]

LANGUAGE_CODE = "en-us"
TIME_ZONE = os.getenv("TIME_ZONE", "UTC")
USE_I18N = True
USE_TZ = True
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

STATIC_URL = "static/"
STATIC_ROOT = BASE_DIR / "staticfiles"
STATICFILES_DIRS = [BASE_DIR / "static"]
MEDIA_URL = "media/"
MEDIA_ROOT = BASE_DIR / "media"

MAX_UPLOAD_SIZE = int(os.getenv("MAX_UPLOAD_SIZE", str(50 * 1024 * 1024)))
if MAX_UPLOAD_SIZE < 1:
    raise RuntimeError("MAX_UPLOAD_SIZE must be a positive number of bytes.")

MAX_IMAGE_UPLOAD_SIZE = int(
    os.getenv("MAX_IMAGE_UPLOAD_SIZE", str(min(MAX_UPLOAD_SIZE, 15 * 1024 * 1024)))
)
MAX_VIDEO_UPLOAD_SIZE = int(os.getenv("MAX_VIDEO_UPLOAD_SIZE", str(MAX_UPLOAD_SIZE)))
MAX_VIDEO_DURATION_SECONDS = int(os.getenv("MAX_VIDEO_DURATION_SECONDS", "180"))
MAX_VIDEO_FRAMES = int(os.getenv("MAX_VIDEO_FRAMES", "5400"))
VIDEO_PROCESSING_CONCURRENCY = int(os.getenv("VIDEO_PROCESSING_CONCURRENCY", "2"))
TEMP_JOB_EXPIRY_HOURS = int(os.getenv("TEMP_JOB_EXPIRY_HOURS", "24"))
DEFAULT_DETECTOR_MODEL = os.getenv("DEFAULT_DETECTOR_MODEL", "yunet").strip().lower()

if min(
    MAX_IMAGE_UPLOAD_SIZE,
    MAX_VIDEO_UPLOAD_SIZE,
    MAX_VIDEO_DURATION_SECONDS,
    MAX_VIDEO_FRAMES,
    VIDEO_PROCESSING_CONCURRENCY,
    TEMP_JOB_EXPIRY_HOURS,
) < 1:
    raise RuntimeError("Upload, video processing, and cleanup limits must be positive.")

CELERY_BROKER_URL = os.getenv("CELERY_BROKER_URL", "").strip()
CELERY_RESULT_BACKEND = (
    os.getenv("CELERY_RESULT_BACKEND", "").strip()
    or CELERY_BROKER_URL
    or "cache+memory://"
)
CELERY_TASK_ALWAYS_EAGER = env_bool("CELERY_TASK_ALWAYS_EAGER", False)
CELERY_ACCEPT_CONTENT = ["json"]
CELERY_TASK_SERIALIZER = "json"
CELERY_RESULT_SERIALIZER = "json"
CELERY_TIMEZONE = TIME_ZONE
CELERY_TASK_TRACK_STARTED = True
VIDEO_TASK_BACKEND = (
    os.getenv("VIDEO_TASK_BACKEND", "celery" if CELERY_BROKER_URL else "local")
    .strip()
    .lower()
)
if VIDEO_TASK_BACKEND not in {"celery", "local"}:
    raise RuntimeError("VIDEO_TASK_BACKEND must be 'celery' or 'local'.")

SESSION_COOKIE_HTTPONLY = True
CSRF_COOKIE_HTTPONLY = False
SESSION_COOKIE_SECURE = not DEBUG
CSRF_COOKIE_SECURE = not DEBUG
VISITOR_COOKIE_NAME = "smart_vision_visitor"
VISITOR_COOKIE_AGE = int(os.getenv("VISITOR_COOKIE_AGE", str(30 * 24 * 60 * 60)))
VISITOR_COOKIE_SECURE = not DEBUG
if VISITOR_COOKIE_AGE < 1:
    raise RuntimeError("VISITOR_COOKIE_AGE must be a positive number of seconds.")
SECURE_SSL_REDIRECT = env_bool("SECURE_SSL_REDIRECT", not DEBUG)
SECURE_HSTS_SECONDS = int(
    os.getenv("SECURE_HSTS_SECONDS", "0" if DEBUG else "31536000")
)
SECURE_HSTS_INCLUDE_SUBDOMAINS = env_bool(
    "SECURE_HSTS_INCLUDE_SUBDOMAINS", False
)
SECURE_HSTS_PRELOAD = env_bool("SECURE_HSTS_PRELOAD", False)
SECURE_CONTENT_TYPE_NOSNIFF = True
SECURE_REFERRER_POLICY = "same-origin"
X_FRAME_OPTIONS = "DENY"
if env_bool("USE_X_FORWARDED_PROTO", False):
    SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")

DATA_UPLOAD_MAX_MEMORY_SIZE = MAX_UPLOAD_SIZE + 1024 * 1024
FILE_UPLOAD_MAX_MEMORY_SIZE = 8 * 1024 * 1024

WEBRTC_STUN_SERVER = os.getenv(
    "WEBRTC_STUN_SERVER", "stun:stun.l.google.com:19302"
)
WEBRTC_TURN_SERVER = os.getenv("WEBRTC_TURN_SERVER", "")
WEBRTC_TURN_SECRET = os.getenv("WEBRTC_TURN_SECRET", "")
WEBRTC_TURN_TTL = int(os.getenv("WEBRTC_TURN_TTL", "3600"))
WEBRTC_MAX_SESSIONS = int(os.getenv("WEBRTC_MAX_SESSIONS", "8"))
WEBRTC_MAX_SESSIONS_PER_VISITOR = int(
    os.getenv(
        "WEBRTC_MAX_SESSIONS_PER_VISITOR",
        os.getenv("WEBRTC_MAX_SESSIONS_PER_USER", "2"),
    )
)
if min(
    WEBRTC_TURN_TTL,
    WEBRTC_MAX_SESSIONS,
    WEBRTC_MAX_SESSIONS_PER_VISITOR,
) < 1:
    raise RuntimeError("WebRTC session limits and TURN TTL must be positive.")

LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "standard": {
            "format": "[{asctime}] {levelname} {name}: {message}",
            "style": "{",
        },
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "formatter": "standard",
        },
    },
    "root": {
        "handlers": ["console"],
        "level": os.getenv("LOG_LEVEL", "INFO" if not DEBUG else "WARNING"),
    },
    "loggers": {
        "detection": {"level": "INFO"},
        "dashboard": {"level": "INFO"},
        "smart_vision": {"level": "INFO"},
    },
}
