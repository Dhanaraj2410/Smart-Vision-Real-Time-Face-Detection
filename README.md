# Smart Vision – Real-Time Face, Eye and Smile Detection System   

A computer-vision application with both a standalone Python/OpenCV desktop mode and a browser-based Django web application. The web app uses browser camera permission and WebRTC to send video to a server-side OpenCV pipeline; it does not open a server webcam.

## Contents

- [Features](#features)
- [Architecture](#architecture)
- [Desktop mode setup](#desktop-mode-setup-windows-powershell)
- [Web application setup](#web-application-setup-windows-powershell)
- [Testing](#testing)
- [Deployment](#deployment)

> **Important:** Haar Cascade smile detection is a visual pattern detector, not a reliable emotion or mental-state detector. Results can be inaccurate and depend on lighting, camera angle and image quality. Face IDs are temporary tracking labels, not identity recognition.

## Features 

- Desktop face detection using OpenCV Haar Cascades
- Eye detection within each detected face
- Smile-pattern detection within the lower face region
- Temporary face tracking IDs using centroid distance
- Live face count and FPS display
- Privacy mode that pixelates detected face regions
- Save annotated screenshots (`S`)
- Record annotated video (`R`)
- Pause/resume (`P`)
- Toggle eye detection (`E`)
- Toggle smile detection (`M`)
- Toggle privacy blur (`B`)
- Show/hide keyboard help (`H`)
- Automatically save session analytics as CSV
- Configurable webcam index and detection parameters
  

### Web application

- Anonymous public access: visitors can use detection, analytics, history, and gallery without registration or sign-in
- A signed, HttpOnly browser identifier scopes session analytics and saved media; it is not a user account
- Django admin remains separately available at `/admin/` for authorized maintenance
- Browser webcam permission through `getUserMedia()` and server-side video processing with `aiortc`
- Image/video uploads use OpenCV YuNet by default, with selectable Haar Cascade fallback
- Crowded/high-resolution uploads can use overlapping native-resolution tiles with duplicate-box suppression
- Adjustable detection model, confidence threshold, minimum face size, small-face mode and balanced/high-accuracy/fast profiles
- Uploaded video is decoded frame by frame at source resolution before the annotated export is resized
- Live, image and video detection default to a 0.45 confidence threshold and 8 px minimum face size; processed frames include high-contrast clipped boxes, temporary IDs and confidence labels
- Video workspace labels the original and processed previews separately and automatically selects the encoded processed MP4 after completion; the progress view reports current-frame faces, total detections, peak simultaneous faces and processing FPS
- Select an available browser camera and capture resolution before starting a live session
- Live face, eye and smile-pattern detection with temporary tracking IDs, processing FPS, peak faces and processed-frame totals
- Face/eye/smile detection toggles, pause/resume, privacy blur, screenshot and recording controls
- Visitor-scoped session history with status/date filters, metric sorting, pagination, range summaries, and filtered CSV/JSON export
- Dashboard comparison of detection metrics from two sessions belonging to the current browser
- Private, visitor-checked screenshot and recording views with upload validation, deletion, and no-store/nosniff response headers
- Separately paginated screenshot and recording galleries
- Visitor-selected media retention (manual, 30, 90, or 365 days); session analytics are retained
- MySQL-backed production configuration using environment variables; SQLite is available only as a local development/test fallback
- Background video jobs use a bounded local executor by default, with optional Celery dispatch when a broker is configured
- Django admin, health endpoint, upload/session limits and WebRTC session capacity limits
- `/healthz/` liveness probe and `/readyz/` database readiness probe


## Changelog

See [CHANGELOG.md](CHANGELOG.md) for release notes, including the lowered
0.45 confidence and 8 px minimum face size defaults.

## Documentation

- [Contributing](docs/CONTRIBUTING.md)
- [Testing](docs/TESTING.md)
- [Deployment](docs/DEPLOYMENT.md)
- [Security and privacy](docs/SECURITY.md)
- [Detection interfaces](docs/API.md)

## Architecture


- `main.py` and `smart_vision/` preserve the optional standalone desktop application.
- `manage.py` starts Django management commands; `config/` contains settings, URLs, ASGI and WSGI entry points.
- `accounts/` preserves legacy user-profile data and admin support; it has no public signup or login routes.
- `detection/` contains signed visitor identity handling, session/media models, upload validation, the OpenCV frame processor and the `aiortc` WebRTC peer lifecycle.
- `dashboard/` provides visitor-scoped metrics and recent activity.
- `templates/` and `static/` contain the responsive Django UI and browser WebRTC client.
- `accounts/tests.py`, `detection/tests.py`, and `detection/test_platform_upgrade.py` contain Django tests; `tests/` contains desktop engine, analytics, and tracking unit tests. WebRTC integration uses a synthetic source, so no physical webcam is required for tests.
  

### Video flow

```text
Browser getUserMedia
  -> WebRTC offer via Django ASGI endpoint
  -> aiortc receives frames
  -> OpenCV YuNet (with Haar Cascade option/fallback) + centroid tracking
  -> annotated video returned over WebRTC
  -> aggregated session data stored in Django ORM/MySQL
```

## Uploaded image and video detection

The web upload pipeline defaults to OpenCV YuNet (`smart_vision/weights/face_detection_yunet_2023mar.onnx`), a compact CPU-capable ONNX detector already included with the project. Its model and weights are distributed through the [OpenCV Zoo YuNet project](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet). Haar Cascade remains available as a fallback and selectable model. No face recognition or identity matching is performed.

YuNet was retained over adding SCRFD or MediaPipe dependencies because the project already bundles its MIT-licensed weights and OpenCV supports CPU inference. OpenCV Zoo publishes WIDER Face validation AP scores of 0.834 (easy), 0.824 (medium), and 0.708 (hard) for YuNet. These upstream benchmark figures are not measurements of this application or proof that every crowd face will be detected.

Large images and video frames are first analyzed at a profile-selected scale and, when **Small-face mode** is enabled, also scanned in overlapping tiles from the original-resolution frame. Tile coordinates and landmarks are mapped back to the source frame, then overlapping boxes are deduplicated with IoU-based suppression. The balanced profile retains full-frame input up to 1280 px and uses 1280 px tiles, reducing a 1920×1080 scan from six tile inferences to two while retaining the full-frame pass and overlap. Video output is resized only after detection and annotation; the selected frame interval defaults to every frame.

| Video setting | Default | Other choices |
|---|---:|---|
| Detector | YuNet | Haar Cascade |
| Confidence threshold | 0.45 | 0.20–0.90 |
| Minimum face size | 8 source pixels | 8–200 px in the UI |
| Processing profile | Balanced | High accuracy or Fast |
| Small-face mode | Enabled | Disable to skip tile scans |
| Video frame interval | Every frame | Every 2nd, 3rd or 5th frame |

During processing, the player is explicitly labelled **Original Video**. Once
the worker finishes, **Processed Video (Face Detection)** becomes available and
is selected automatically. This preview is the generated MP4 written by the
video worker; the interface does not simulate boxes on the original video.
When privacy blur is enabled, face pixels remain blurred and the detection
outline/temporary ID are still drawn on top so detections remain visible.

High-accuracy mode uses smaller, higher-overlap tiles; Fast mode uses a lower full-frame scale and larger tiles. The balanced profile keeps its full-frame pass at up to 1280 px, and the live processor caps detector input at 960 px on its long side. Tiling can increase CPU time substantially on 4K images and video. YuNet is lightweight and practical for CPU deployment, but profile/tiling changes have not yet been benchmarked against a labeled crowd-image dataset; they do not guarantee that every visible face will be found. Extreme profiles, occlusion, motion blur, poor lighting and faces below the detector's useful pixel range can still reduce recall.

The video worker logs decoder metadata and frame-level detection counts at debug level. A video that opens but yields no readable frames is marked failed with a decoder/codec error instead of being reported as a successful zero-frame result. Synthetic end-to-end tests verify custom-setting propagation, multiple mocked boxes, visible outlines in the encoded MP4, full frame decoding and error handling; they are not accuracy benchmarks. The screenshot's source video was not provided, so real YuNet recall on that exact clip remains unverified.

## Project structure

```text
smart_vision_project/
│
├── manage.py
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
├── .env.example
├── config/
│   ├── settings.py
│   ├── urls.py
│   ├── asgi.py
│   └── wsgi.py
├── accounts/
├── dashboard/
├── detection/
│   └── test_platform_upgrade.py
├── smart_vision/
│   ├── __init__.py
│   ├── app.py
│   ├── analytics.py
│   ├── config.py
│   ├── detector.py
│   └── tracker.py
│
├── tests/
│   ├── test_analytics.py
│   ├── test_engine.py
│   └── test_tracker.py
├── templates/
├── static/
├── media/                    # Local private uploads; ignored by Git
└── outputs/
    ├── screenshots/
    ├── recordings/
    └── logs/
```

## Requirements

- Python 3.10 or newer
- A camera for live desktop or browser detection
- Windows, macOS or Linux
- OpenCV and Django dependencies from `requirements.txt`
- MySQL 8+ for production
- SQLite for local development and tests only

The desktop application uses a local camera. The web application requires
camera permission in the browser and uses the server's detector pipeline.

## Desktop mode setup (Windows PowerShell)

```powershell
# 1. Open the project folder
cd smart_vision_project

# 2. Create a virtual environment
py -m venv .venv

# 3. Activate it
.\.venv\Scripts\Activate.ps1

# 4. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 5. Run the project
python main.py
```

Run all commands from the repository root, which contains `main.py`,
`manage.py`, and `requirements.txt`.

If the webcam is not camera `0`, select another device index:

```powershell
python main.py --camera-index 1
```

Run the unit tests from the project root:

```powershell
python -m unittest discover -s tests -v
```

If PowerShell blocks activation, run this command for the current terminal session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Web application setup (Windows PowerShell)

The browser application uses Uvicorn/ASGI for its long-lived WebRTC peer
connections. `python manage.py runserver` is a compatibility wrapper that now
starts the ASGI application through Uvicorn, so it supports live WebRTC too.
For explicit control of Uvicorn options, use the direct Uvicorn command.

For local development, create and activate a virtual environment before
installing dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Docker quick start

For a containerized local stack with MySQL, Redis, Celery, and Uvicorn:

```powershell
Copy-Item .env.example .env
docker compose up --build
```

Edit `.env` before starting the stack and replace every placeholder secret.
The web application is then available at `http://127.0.0.1:8000/`.

The Compose startup process applies database migrations and starts the
Uvicorn application and Celery worker according to the repository's Compose
configuration.

1. Install MySQL 8+ and create an application database and a dedicated user:

   ```sql
   CREATE DATABASE smart_vision_db
     CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
   CREATE USER 'smart_vision_app'@'localhost'
     IDENTIFIED BY 'REPLACE_WITH_A_STRONG_LOCAL_PASSWORD';
   GRANT ALL PRIVILEGES ON smart_vision_db.* TO 'smart_vision_app'@'localhost';
   ```

2. Create and edit the local environment file. Do not commit it:

   ```powershell
   Copy-Item .env.example .env
   python -c "import secrets; print(secrets.token_urlsafe(50))"
   ```

   Set the generated value as `SECRET_KEY` in `.env`, then set `DB_USER`,
   `DB_PASSWORD`, `DB_HOST`, and the other database values for your MySQL
   instance. The example uses a dedicated application account; do not use
   MySQL's root account for the app. If MySQL is not available during local
   development, set `DB_NAME=` in `.env` to select the SQLite development
   fallback.

3. Install packages, initialize the database, and create an administrator:

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   python manage.py check
   python manage.py migrate
   python manage.py createsuperuser
   ```

4. Start the ASGI server and open `http://127.0.0.1:8000/`:

   ```powershell
   uvicorn config.asgi:application --host 127.0.0.1 --port 8000 --reload
   ```

   The Django admin is at `/admin/`. Browser camera APIs allow localhost; a
   deployed site must use HTTPS. The browser asks for camera permission, and
   no camera is opened automatically.

## Database and environment configuration

`config/settings.py` reads `.env` through `python-dotenv`. The settings include
MySQL database name, user, password, host, port, and connection lifetime.
Production refuses to start without `SECRET_KEY` and `DB_NAME`. MySQL is the
production database; SQLite is only a convenient local/test fallback when
`DB_NAME` is empty.

Never commit `.env` or real database credentials. Keep a local copy based on
`.env.example`, and replace all example passwords and keys before startup.

Important values in `.env.example`:

| Variable | Purpose |
|---|---|
| `SECRET_KEY` | Django signing key; keep private and rotate deliberately |
| `DEBUG` | `True` only for local development; set `False` in production |
| `ALLOWED_HOSTS` | Comma-separated hostnames |
| `CSRF_TRUSTED_ORIGINS` | Full HTTPS origins for cross-host proxy setups |
| `DB_*` | MySQL connection settings |
| `WEBRTC_STUN_SERVER` | STUN URL(s), comma-separated |
| `WEBRTC_TURN_SERVER` | Optional TURN URL(s), comma-separated |
| `WEBRTC_TURN_SECRET` | Shared secret for generating short-lived TURN credentials |
| `WEBRTC_MAX_SESSIONS*` | Global and per-visitor live-stream limits |
| `VISITOR_COOKIE_AGE` | Visitor browser identifier lifetime in seconds |
| `MAX_UPLOAD_SIZE` | Maximum recording upload size in bytes |

## Session history and media retention

The session history page supports status and date-range filters, sorting by
start time, face detections or FPS, and paginated results. Its summary, CSV,
and JSON exports use the selected filters and include only the current
browser's sessions.

Automatic media cleanup is **off by default**. Users can choose a retention
period in the Gallery; the default is manual deletion. Configured retention
applies only to screenshots and recordings, preserves session analytics, and
skips media attached to active sessions.

Preview eligible deletions first:

```powershell
python manage.py cleanup_expired_media
```

Only run cleanup after reviewing the counts. To delete expired media, explicitly
add `--execute`; use `--visitor-id <uuid>` to limit an operation to one browser
identity. `--user-id <id>` remains available for legacy account-owned records:

```powershell
python manage.py cleanup_expired_media --visitor-id 00000000-0000-0000-0000-000000000000 --execute
```

The command never deletes session records or analytics. If scheduling it, run
the dry run during setup and schedule `--execute` only after confirming the
configured retention policy and backup requirements.

## Tests and checks

Run the Django tests (including a synthetic end-to-end aiortc video exchange),
the standalone unit tests, and basic static checks:

```powershell
python manage.py check
python manage.py makemigrations --check --dry-run
python manage.py test
python -m unittest discover -s tests -v
node --check static/js/live_detection.js
```

The WebRTC and upload-video tests use generated frames and do not require an
attached physical webcam or external image datasets. They verify pipeline
behavior, not face-detection recall. MySQL connectivity and real-browser
permission flows must be checked against the developer's configured
database/browser.

Run a focused Django module with:

```powershell
python manage.py test detection.tests
```

## Desktop keyboard controls

| Key | Action |
|---|---|
| Q / Esc | Quit |
| S | Save screenshot |
| R | Start/stop video recording |
| P | Pause/resume |
| E | Toggle eye detection |
| M | Toggle smile detection |
| B | Toggle privacy blur |
| H | Show/hide help |

## Desktop output files

- Screenshots: `outputs/screenshots/`
- Recordings: `outputs/recordings/`
- Session CSV reports: `outputs/logs/`

The CSV report records session start/end, processed frame count, maximum
faces in a frame, total face detections, and the number of frames with at least
one eye or smile-pattern detection. Report filenames include microseconds to
avoid overwriting sessions started within the same second.

## Desktop configuration

Edit `smart_vision/config.py` to change:

- `CAMERA_INDEX = 0` (try `1` for another camera)
- Face `scaleFactor`, `minNeighbors` and minimum size
- Haar Cascade XML file paths (normally supplied by OpenCV)

The web application uses `.env` and `config/settings.py`; it does not use
`cv2.VideoCapture(0)`. Existing desktop output folders remain independent of
web-app media storage.

## Production deployment

Use a persistent Linux VM or container platform that supports long-running
ASGI processes and WebRTC UDP traffic. Pair it with a managed MySQL database,
HTTPS reverse proxy, TURN service, and a private persistent media volume. A
serverless host or a platform that blocks UDP is not suitable for this
server-processed WebRTC design.

On the host, configure secrets through the platform's secret manager (not Git)
and set `DEBUG=False`, a generated `SECRET_KEY`, `ALLOWED_HOSTS`,
`CSRF_TRUSTED_ORIGINS`, and the MySQL `DB_*` values. Behind a trusted TLS
terminating proxy, set `USE_X_FORWARDED_PROTO=True` only if that proxy
overwrites `X-Forwarded-Proto`. Set `SECURE_SSL_REDIRECT=True` and retain the
production HSTS default only after HTTPS is working.

Then run:

```bash
python -m pip install -r requirements.txt
python manage.py check --deploy
python manage.py migrate
python manage.py collectstatic --noinput
uvicorn config.asgi:application --host 0.0.0.0 --port 8000 --workers 1
```

Terminate TLS at the reverse proxy and forward requests to Uvicorn. Configure
the firewall and proxy to allow WebRTC media traffic; provide a TURN URL and a
Coturn-compatible shared `WEBRTC_TURN_SECRET` when peers cannot connect
directly. The app creates short-lived TURN credentials; do not put permanent
TURN credentials in browser code.

Live peer objects are process-local. Keep one Uvicorn worker per instance and
use sticky routing for the browser's signaling/close requests; do not increase
worker count without moving peer lifecycle state to a shared media service.
Mount `MEDIA_ROOT` on persistent private storage. Do not expose it as a public
static directory: media downloads are owner-authorized Django views. Consider a
private object-storage backend before horizontal scaling.

After worker restarts, an operator may mark old active rows as failed:

```bash
python manage.py close_stale_sessions --older-than-minutes 1440
```

Schedule that command conservatively; it marks old sessions failed and should
not be used with a cutoff shorter than the maximum expected live session.

## Troubleshooting

**Camera does not open**
- Close apps that may already be using the webcam.
- Check Windows camera privacy permissions.
- Try `CAMERA_INDEX = 1` in `smart_vision/config.py`.

**Cascade file error**
- Install OpenCV in the active virtual environment: `python -m pip install --upgrade opencv-python`.
- Do not install `opencv-python` and `opencv-contrib-python` together in the same environment unless you know how to manage the shared `cv2` package.

**Crowded images or small faces are missed**
- Keep **Small-face mode** enabled and try the **High accuracy** profile.
- Lower the confidence threshold carefully or reduce the minimum face size; both can increase false positives.
- YuNet still has limits with tiny, profile, occluded or blurred faces. Review the selected model shown with the image results.

**Uploaded video fails or has no decoded frames**
- Check the worker logs for decoder, codec, frame-count and model details.
- Re-export a corrupted or unsupported source as a standard H.264 MP4, then retry.
- Keep frame interval at **Every frame** when faces may appear only briefly; larger intervals can skip them.

**Slow performance**
- Reduce camera resolution or increase face `scaleFactor`.
- Reduce `minNeighbors` only if you need more detections; this can increase false positives.
- For large uploads, switch from High accuracy to Balanced or Fast, or disable Small-face mode.

**No smile detection**
- Smile Haar Cascades can be inconsistent. Face the camera, use even lighting and adjust `SMILE_MIN_NEIGHBORS` in `smart_vision/config.py`.

**Webcam permission is denied or unavailable**
- Allow camera access in the browser and operating-system privacy settings.
- Use `localhost` during development or HTTPS in deployment. Camera permission is granted by the visitor's browser; the server does not access a local camera.
- Close other applications using the camera and reload the detection page.

**WebRTC connection fails**
- Check browser/server network access and firewall UDP rules.
- Configure a TURN service with `WEBRTC_TURN_SERVER` and its shared `WEBRTC_TURN_SECRET`; STUN alone does not work on every NAT.
- Use an ASGI server (`uvicorn config.asgi:application`), not a WSGI-only deployment.
- Confirm the camera is available to the browser and is not exclusively owned
  by another application.

**MySQL authentication fails**
- Confirm the service is running, the dedicated application user/password match `.env`, the database exists, and the user has privileges on that database.
- Do not use the MySQL root account for the Django application.

**Dashboard or history cannot reach the database**
- Confirm the database service is running and `DB_*` values are configured correctly.
- Check the application logs for connection details; the browser should show a friendly service error, not a database traceback.
- Use `/healthz/` for process liveness and `/readyz/` for database and media-write readiness.
- Route traffic away from a node when its readiness probe fails; liveness only
  indicates that the process is running.

**Uploads are rejected**
- Screenshots must be valid JPEG, PNG or WebP images and are limited to 15 MB.
- Recordings must be valid WebM or MP4 files and cannot exceed `MAX_UPLOAD_SIZE`.
- Verify both Django upload limits and reverse-proxy body limits when a large
  upload reaches the proxy but is rejected by the application.

## Limitations and responsible use

- This project does not identify people or verify identity.
- Smile detection is not a scientifically reliable measure of emotion.
- Detection can fail with low light, occlusion, masks, unusual angles or different camera quality.
- Use the privacy blur option when recording or sharing demonstrations.
- Get consent before recording other people and follow applicable privacy rules.

## GitHub workflow

The existing Git history and `origin` should be preserved. Confirm the branch
and remote before committing; stage only intended source files. `.env`,
database files, generated media, caches, and collected static output are
ignored.

```bash
git status --short --branch
git remote -v
git add config accounts dashboard detection templates static requirements.txt .env.example README.md
git status --short
git commit -m "Add Django Smart Vision web application"
git push origin main
```

Use separate commits for real, independently reviewable changes. Do not create
empty commits or rewrite existing history to inflate the commit count.

## Suggested future improvements

1. Benchmark YuNet and alternative CPU/GPU detectors against a licensed, labeled crowd-face dataset before changing the default model.
2. Add a private cloud object-storage backend with lifecycle policies for media.
3. Add browser-based accessibility improvements and localized UI strings.
4. Add a dedicated SFU/media service for deployments requiring many concurrent streams.

## Resume description

**Smart Vision – Real-Time Face, Eye & Smile Detection | Python, OpenCV, Computer Vision**
- Built a Python/OpenCV desktop application and Django web application for real-time face, eye and smile-pattern detection.
- Integrated YuNet and Haar Cascade detection, overlapping small-face image/video tiling, frame-by-frame annotated video export, temporary tracking, and WebRTC live processing.
- Implemented anonymous browser-scoped session analytics, private screenshot/recording storage, dashboard visualizations and CSV exports using Django ORM with MySQL deployment support.
  

**Deployment status:** 
The repository contains deployment configuration guidance, but no public instance has been deployed. A final live URL requires a hosting provider, domain, TURN service, and configured MySQL credentials.
