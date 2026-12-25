
from pathlib import Path
from time import perf_counter
from collections import deque

import cv2

BASE_DIR = Path(__file__).resolve().parents[2]
VIDEO_PATH = BASE_DIR / "samples" / "videos" / "car.mp4"

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

source_fps = cap.get(cv2.CAP_PROP_FPS)

if source_fps <= 0:
    source_fps = 30

frame_budget = 1000 / source_fps

mode = "original"
processing_times = deque(maxlen=30)

try:
    while True:
        frame_start = perf_counter()

        ret, frame = cap.read()

        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = cap.read()

            if not ret:
                break

        # Start processing timer
        processing_start = perf_counter()

        if mode == "gray":
            gray = cv2.cvtColor(
                frame, cv2.COLOR_BGR2GRAY
            )
            display = cv2.cvtColor(
                gray, cv2.COLOR_GRAY2BGR
            )

        elif mode == "edges":
            gray = cv2.cvtColor(
                frame, cv2.COLOR_BGR2GRAY
            )
            edges = cv2.Canny(gray, 100, 200)
            display = cv2.cvtColor(
                edges, cv2.COLOR_GRAY2BGR
            )

        else:
            display = frame.copy()

        # Measure processing time
        processing_ms = (
            perf_counter() - processing_start
        ) * 1000

        processing_times.append(processing_ms)

        avg_ms = (
            sum(processing_times)
            / len(processing_times)
        )

        processing_fps = (
            1000 / avg_ms if avg_ms > 0 else 0
        )

        # Performance status
        is_realtime = avg_ms <= frame_budget

        color = (
            (0, 255, 0)
            if is_realtime
            else (0, 0, 255)
        )

        lines = [
            f"Mode: {mode.upper()}",
            f"Source FPS: {source_fps:.2f}",
            f"Processing: {avg_ms:.2f} ms",
            f"Processing capacity: {processing_fps:.2f} FPS",
            f"Frame budget: {frame_budget:.2f} ms"
        ]

        # Draw information panel
        cv2.rectangle(
            display,
            (10, 10),
            (450, 160),
            (0, 0, 0),
            -1
        )

        for index, text in enumerate(lines):
            cv2.putText(
                display,
                text,
                (20, 35 + index * 27),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                1,
                cv2.LINE_AA
            )

        cv2.imshow("Vision - Performance", display)

        # Adjust delay to match source FPS
        elapsed_ms = (
            perf_counter() - frame_start
        ) * 1000

        delay = max(
            1,
            round(frame_budget - elapsed_ms)
        )

        key = cv2.waitKey(delay) & 0xFF

        if key == ord("q"):
            break

        elif key == ord("1"):
            mode = "original"
            processing_times.clear()

        elif key == ord("2"):
            mode = "gray"
            processing_times.clear()

        elif key == ord("3"):
            mode = "edges"
            processing_times.clear()

        elif key == ord("r"):
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            processing_times.clear()

finally:
    cap.release()
    cv2.destroyAllWindows()
