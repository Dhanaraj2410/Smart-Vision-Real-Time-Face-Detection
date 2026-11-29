# Smart Vision – Real-Time Face, Eye & Smile Detection System

A Python + OpenCV computer-vision project that detects faces, eyes and smile-like patterns from a webcam feed. It includes a live HUD, temporary face IDs, privacy blur, screenshots, video recording, pause/resume controls and CSV session analytics.

> **Important:** Haar Cascade smile detection is a visual pattern detector, not a reliable emotion or mental-state detector. Results can be inaccurate and depend on lighting, camera angle and image quality. Face IDs are temporary tracking labels, not identity recognition.

## Features

- Real-time face detection using Haar Cascade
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

## Architecture

- `main.py` starts the application.
- `smart_vision/app.py` owns webcam capture, the display loop, keyboard
  controls, screenshots and video recording.
- `smart_vision/detector.py` performs grayscale preprocessing and Haar Cascade
  face, eye and smile-pattern detection.
- `smart_vision/tracker.py` assigns temporary IDs by matching face centroids
  between consecutive frames.
- `smart_vision/analytics.py` collects session metrics and writes the CSV
  report.
- `smart_vision/config.py` centralizes output paths, cascade paths and detector
  tuning parameters.
- `tests/` contains unit tests for tracking and analytics.

## Project structure

```text
smart_vision_project/
│
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
│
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
│   └── test_tracker.py
│
└── outputs/
    ├── screenshots/
    ├── recordings/
    └── logs/
```

## Requirements

- Python 3.9 or newer
- Webcam
- Windows, macOS or Linux
- OpenCV

## Setup (Windows PowerShell)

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

Run the unit tests from the project root:

```powershell
python -m unittest discover -s tests -v
```

If PowerShell blocks activation, run this command for the current terminal session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Keyboard controls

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

## Output files

- Screenshots: `outputs/screenshots/`
- Recordings: `outputs/recordings/`
- Session CSV reports: `outputs/logs/`

The CSV report records session start/end, processed frame count, maximum
faces in a frame, total face detections, and the number of frames with at least
one eye or smile-pattern detection. Report filenames include microseconds to
avoid overwriting sessions started within the same second.

## Configuration

Edit `smart_vision/config.py` to change:

- `CAMERA_INDEX = 0` (try `1` for another camera)
- Face `scaleFactor`, `minNeighbors` and minimum size
- Haar Cascade XML file paths (normally supplied by OpenCV)

## Troubleshooting

**Camera does not open**
- Close apps that may already be using the webcam.
- Check Windows camera privacy permissions.
- Try `CAMERA_INDEX = 1` in `smart_vision/config.py`.

**Cascade file error**
- Install OpenCV in the active virtual environment: `python -m pip install --upgrade opencv-python`.
- Do not install `opencv-python` and `opencv-contrib-python` together in the same environment unless you know how to manage the shared `cv2` package.

**Slow performance**
- Reduce camera resolution or increase face `scaleFactor`.
- Reduce `minNeighbors` only if you need more detections; this can increase false positives.

**No smile detection**
- Smile Haar Cascades can be inconsistent. Face the camera, use even lighting and adjust `SMILE_MIN_NEIGHBORS` in `smart_vision/config.py`.

## Limitations and responsible use

- This project does not identify people or verify identity.
- Smile detection is not a scientifically reliable measure of emotion.
- Detection can fail with low light, occlusion, masks, unusual angles or different camera quality.
- Use the privacy blur option when recording or sharing demonstrations.
- Get consent before recording other people and follow applicable privacy rules.

## Suggested future improvements

1. Replace Haar Cascades with a modern face detector such as MediaPipe or a YOLO face model.
2. Add a proper graphical dashboard with charts and exportable reports.
3. Add face landmark detection for more robust eye-region analysis.
4. Add unit tests and a benchmark script.
5. Package the application for desktop use.

## Resume description

**Smart Vision – Real-Time Face, Eye & Smile Detection | Python, OpenCV, Computer Vision**
- Developed a real-time webcam-based computer vision application using Haar Cascade classifiers.
- Implemented face, eye and smile-pattern detection with region-of-interest processing and temporary centroid-based tracking IDs.
- Added FPS monitoring, privacy blur, screenshot capture, video recording, keyboard controls and CSV session analytics.

## GitHub commit suggestion

```bash
git add .
git commit -m "Build Smart Vision real-time face and feature detection system"
git push origin main
```
