import argparse
from pathlib import Path
import time
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = "face_landmarker.task"

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH_TOP, MOUTH_BOTTOM = 13, 14
MOUTH_LEFT, MOUTH_RIGHT = 61, 291


def dist(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))


def calc_ear(pts, idx, w, h):
    p = [(pts[i].x * w, pts[i].y * h) for i in idx]
    vertical = (dist(p[1], p[5]) + dist(p[2], p[4])) / 2.0
    horizontal = dist(p[0], p[3]) + 1e-6
    return vertical / horizontal


def calc_mar(pts, w, h):
    top = (pts[MOUTH_TOP].x * w, pts[MOUTH_TOP].y * h)
    bot = (pts[MOUTH_BOTTOM].x * w, pts[MOUTH_BOTTOM].y * h)
    left = (pts[MOUTH_LEFT].x * w, pts[MOUTH_LEFT].y * h)
    right = (pts[MOUTH_RIGHT].x * w, pts[MOUTH_RIGHT].y * h)
    return dist(top, bot) / (dist(left, right) + 1e-6)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="Path to video file (e.g. test_driver.mp4)")
    parser.add_argument("--loop", action="store_true", help="Loop video continuously")
    args = parser.parse_args()

    video_path = Path(args.source)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path.resolve()}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV cannot open video: {video_path.resolve()}")

    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
    )

    safety_score = 100.0
    closed_frames = 0
    yawn_frames = 0
    yawn_count = 0
    yawning_active = False
    last_ts_ms = -1

    with vision.FaceLandmarker.create_from_options(options) as detector:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                if args.loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break

            frame = cv2.resize(frame, (640, 480))
            h, w, _ = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            ts_ms = int(time.monotonic() * 1000)
            if ts_ms <= last_ts_ms:
                ts_ms = last_ts_ms + 1
            last_ts_ms = ts_ms

            result = detector.detect_for_video(mp_image, ts_ms)
            status = "SAFE"
            ear, mar = 0.0, 0.0

            if result.face_landmarks:
                pts = result.face_landmarks[0]
                ear = (calc_ear(pts, LEFT_EYE, w, h) + calc_ear(pts, RIGHT_EYE, w, h)) / 2.0
                mar = calc_mar(pts, w, h)

                for lm in pts[::4]:
                    cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 1, (0, 255, 255), -1)

                if ear < 0.20:
                    closed_frames += 1
                else:
                    closed_frames = max(0, closed_frames - 2)

                if mar > 0.65:
                    yawn_frames += 1
                    if yawn_frames >= 8 and not yawning_active:
                        yawn_count += 1
                        yawning_active = True
                else:
                    yawn_frames = 0
                    yawning_active = False

                if closed_frames >= 20:
                    status = "DROWSY ALERT"
                    safety_score = max(0.0, safety_score - 0.5)
                elif yawning_active:
                    status = "YAWNING DETECTED"
                    safety_score = max(0.0, safety_score - 0.2)
                else:
                    safety_score = min(100.0, safety_score + 0.05)

            panel = np.zeros((480, 260, 3), dtype=np.uint8)
            cv2.putText(panel, "MONITOR HUD", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
            cv2.putText(panel, f"SCORE: {safety_score:.0f}/100", (15, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.putText(panel, f"EAR: {ear:.2f}  MAR: {mar:.2f}", (15, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
            cv2.putText(panel, f"YAWNS: {yawn_count}", (15, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 215, 255), 2)
            cv2.putText(panel, f"STATUS: {status}", (15, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 80, 255) if status != "SAFE" else (0, 255, 0), 2)

            combined = np.hstack((frame, panel))
            cv2.imshow("Driver Safety Monitor", combined)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
