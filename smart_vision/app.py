import argparse
import math
import cv2
from datetime import datetime
import time

from . import config
from .analytics import SessionAnalytics
from .detector import VisionDetector
from .tracker import CentroidTracker


HELP_TEXT = [
    "Q / ESC : Quit",
    "S       : Save screenshot",
    "R       : Start / stop video recording",
    "P       : Pause / resume",
    "E       : Toggle eye detection",
    "M       : Toggle smile detection",
    "B       : Toggle face blur (privacy mode)",
    "H       : Show / hide help",
]


def draw_label(frame, text, position, color=(255, 255, 255), scale=0.55):
    cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, 2, cv2.LINE_AA)


def timestamped_output_path(directory, stem, suffix, now=None):
    """Build a timestamped output path that remains unique within one second."""
    timestamp = (now or datetime.now()).strftime("%Y%m%d_%H%M%S_%f")
    return directory / f"{stem}_{timestamp}{suffix}"


def camera_recording_fps(camera):
    """Return a plausible capture FPS, falling back when drivers report junk."""
    reported_fps = float(camera.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(reported_fps) or not 1.0 <= reported_fps <= 120.0:
        return 20.0
    return reported_fps


def update_fps(fps, previous_time, now):
    """Smooth frame-rate estimates while guarding against zero elapsed time."""
    instant_fps = 1.0 / max(now - previous_time, 1e-6)
    return instant_fps if fps == 0 else 0.85 * fps + 0.15 * instant_fps


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run the Smart Vision desktop app.")
    parser.add_argument(
        "--camera-index",
        type=int,
        default=config.CAMERA_INDEX,
        help="webcam index to open (default: %(default)s)",
    )
    arguments = parser.parse_args(argv)
    if arguments.camera_index < 0:
        parser.error("--camera-index must be zero or greater")
    return arguments


def run(camera_index=None):
    detector = VisionDetector()
    tracker = CentroidTracker()
    analytics = SessionAnalytics()

    camera_index = config.CAMERA_INDEX if camera_index is None else camera_index
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            "Webcam could not be opened. Check camera permissions or change "
            "CAMERA_INDEX in smart_vision/config.py."
        )

    detect_eyes = True
    detect_smiles = True
    privacy_blur = False
    show_help = True
    paused = False
    recording = False
    video_writer = None
    fps = 0.0
    previous_time = time.perf_counter()
    last_results = []

    print("Smart Vision started. Press H in the video window to view controls.")

    try:
        while True:
            if not paused:
                ok, frame = camera.read()
                if not ok:
                    print("Camera frame could not be read.")
                    break

                results = detector.analyze(frame, detect_eyes, detect_smiles)
                analytics.update(results)
                boxes = [item["box"] for item in results]
                ids = tracker.update(boxes)
                last_results = results

                # FPS estimate
                now = time.perf_counter()
                fps = update_fps(fps, previous_time, now)
                previous_time = now

                for index, item in enumerate(results):
                    x, y, w, h = item["box"]
                    object_id = ids[index]

                    if privacy_blur:
                        face_crop = frame[y:y + h, x:x + w]
                        if face_crop.size:
                            small = cv2.resize(
                                face_crop, (max(1, w // 12), max(1, h // 12))
                            )
                            frame[y:y + h, x:x + w] = cv2.resize(
                                small, (w, h), interpolation=cv2.INTER_NEAREST
                            )
                    else:
                        cv2.rectangle(
                            frame, (x, y), (x + w, y + h), (255, 120, 0), 2
                        )

                    draw_label(
                        frame, f"Face ID: {object_id}", (x, max(22, y - 10)),
                        (0, 255, 255)
                    )

                    if not privacy_blur:
                        for ex, ey, ew, eh in item["eyes"]:
                            cv2.rectangle(
                                frame,
                                (x + ex, y + ey),
                                (x + ex + ew, y + ey + eh),
                                (0, 220, 0),
                                2
                            )
                        for sx, sy, sw, sh in item["smiles"]:
                            smile_y = y + int(h * 0.45) + sy
                            cv2.rectangle(
                                frame,
                                (x + sx, smile_y),
                                (x + sx + sw, smile_y + sh),
                                (0, 0, 255),
                                2
                            )

                    if item["smiles"]:
                        draw_label(
                            frame,
                            "Smile detected",
                            (x, min(frame.shape[0] - 10, y + h + 22)),
                            (0, 0, 255)
                        )

                # HUD
                face_count = len(results)
                status = "REC" if recording else "LIVE"
                draw_label(
                    frame, f"SMART VISION | {status}", (12, 25), (0, 255, 255),
                    0.65
                )
                draw_label(frame, f"Faces: {face_count}   FPS: {fps:.1f}", (12, 52))
                draw_label(
                    frame,
                    f"Eyes: {'ON' if detect_eyes else 'OFF'}  "
                    f"Smile: {'ON' if detect_smiles else 'OFF'}",
                    (12, 78)
                )
                draw_label(frame, f"Privacy blur: {'ON' if privacy_blur else 'OFF'}",
                           (12, 104), (0, 220, 220))

                if show_help:
                    panel_x = max(12, frame.shape[1] - 245)
                    cv2.rectangle(
                        frame,
                        (panel_x - 8, 12),
                        (frame.shape[1] - 12, 12 + 22 * len(HELP_TEXT) + 8),
                        (35, 35, 35),
                        -1
                    )
                    for i, line in enumerate(HELP_TEXT):
                        draw_label(frame, line, (panel_x, 35 + i*22), scale=0.43)

                if recording and video_writer is not None:
                    video_writer.write(frame)

            else:
                frame = frame.copy()
                draw_label(
                    frame, "PAUSED - press P to resume", (20, 35),
                    (0, 255, 255), 0.7
                )

            cv2.imshow(config.WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break
            elif key == ord("p"):
                paused = not paused
                previous_time = time.perf_counter()
            elif key == ord("e"):
                detect_eyes = not detect_eyes
            elif key == ord("m"):
                detect_smiles = not detect_smiles
            elif key == ord("b"):
                privacy_blur = not privacy_blur
            elif key == ord("h"):
                show_help = not show_help
            elif key == ord("s"):
                path = timestamped_output_path(
                    config.SCREENSHOT_DIR,
                    "smart_vision",
                    ".jpg",
                )
                if cv2.imwrite(str(path), frame):
                    print(f"Screenshot saved: {path}")
                else:
                    print(f"Could not save screenshot: {path}")
            elif key == ord("r"):
                if not recording:
                    path = timestamped_output_path(
                        config.RECORDING_DIR,
                        "smart_vision",
                        ".mp4",
                    )
                    height, width = frame.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    video_writer = cv2.VideoWriter(
                        str(path),
                        fourcc,
                        camera_recording_fps(camera),
                        (width, height),
                    )
                    if not video_writer.isOpened():
                        video_writer.release()
                        video_writer = None
                        print(
                            "Could not start video recording. "
                            "Check MP4 codec support."
                        )
                    else:
                        recording = True
                        print(f"Recording started: {path}")
                else:
                    recording = False
                    if video_writer is not None:
                        video_writer.release()
                        video_writer = None
                    print("Recording stopped.")

    finally:
        if video_writer is not None:
            video_writer.release()
        camera.release()
        cv2.destroyAllWindows()
        log_path = analytics.save()
        json_log_path = analytics.save_json()
        print(f"Session analytics saved: {log_path}")
        print(f"Session JSON analytics saved: {json_log_path}")
        print("Smart Vision closed.")


if __name__ == "__main__":
    run(camera_index=parse_args().camera_index)
