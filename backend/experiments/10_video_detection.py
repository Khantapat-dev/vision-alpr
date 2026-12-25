
from pathlib import Path
from time import perf_counter
from collections import deque

import cv2
import torch
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = BASE_DIR / "weights" / "yolo11n.pt"
VIDEO_PATH = BASE_DIR / "samples" / "videos" / "car.mp4"

# Configuration
CONFIDENCE = 0.25
IMAGE_SIZE = 640

device = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

print(f"Device: {device}")

# Load model once
model = YOLO(str(MODEL_PATH))

# Open video
cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

source_fps = cap.get(cv2.CAP_PROP_FPS)

if source_fps <= 0:
    source_fps = 30

frame_budget = 1000 / source_fps

inference_times = deque(maxlen=30)
loop_times = deque(maxlen=30)

frame_count = 0

print(f"Source FPS: {source_fps:.2f}")
print("Starting video detection...")

try:
    while True:
        frame_start = perf_counter()

        ret, frame = cap.read()

        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = cap.read()

            if not ret:
                break

        frame_count += 1

        # AI inference
        inference_start = perf_counter()

        results = model.predict(
            source=frame,
            device=device,
            conf=CONFIDENCE,
            imgsz=IMAGE_SIZE,
            verbose=False
        )

        inference_ms = (
            perf_counter() - inference_start
        ) * 1000

        inference_times.append(inference_ms)

        avg_inference_ms = (
            sum(inference_times)
            / len(inference_times)
        )

        result = results[0]

        # Draw detections
        display = result.plot()

        object_count = len(result.boxes)

        actual_fps = (
            1000 / (sum(loop_times) / len(loop_times))
            if loop_times
            else 0
        )

        # Performance information
        lines = [
            f"Device: {device.upper()}",
            f"Source FPS: {source_fps:.2f}",
            f"Actual FPS: {actual_fps:.2f}",
            f"Inference: {avg_inference_ms:.2f} ms",
            f"Objects: {object_count}",
            f"Frames processed: {frame_count}"
        ]

        cv2.rectangle(
            display,
            (10, 10),
            (330, 185),
            (0, 0, 0),
            -1
        )

        for index, text in enumerate(lines):
            cv2.putText(
                display,
                text,
                (20, 35 + index * 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                1,
                cv2.LINE_AA
            )

        cv2.imshow(
            "Vision - Video Detection",
            display
        )

        # Match original video speed
        elapsed_ms = (
            perf_counter() - frame_start
        ) * 1000

        delay = max(
            1,
            round(frame_budget - elapsed_ms)
        )

        key = cv2.waitKey(delay) & 0xFF

        loop_ms = (
            perf_counter() - frame_start
        ) * 1000

        loop_times.append(loop_ms)

        if key == ord("q"):
            break

        elif key == ord("r"):
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            inference_times.clear()
            loop_times.clear()
            frame_count = 0

finally:
    cap.release()
    cv2.destroyAllWindows()

    print("=" * 50)
    print("Video Detection Summary")
    print("=" * 50)

    print(f"Frames processed: {frame_count}")

    if inference_times:
        avg_ms = (
            sum(inference_times)
            / len(inference_times)
        )

        print(f"Recent average inference: {avg_ms:.2f} ms")

    if loop_times:
        avg_loop_ms = (
            sum(loop_times)
            / len(loop_times)
        )

        print(f"Recent actual FPS: {1000 / avg_loop_ms:.2f}")

    print("Program closed")
