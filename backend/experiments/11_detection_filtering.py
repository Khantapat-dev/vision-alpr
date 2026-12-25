
from pathlib import Path
from time import perf_counter

import cv2
import torch
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = BASE_DIR / "weights" / "yolo11n.pt"
VIDEO_PATH = BASE_DIR / "samples" / "videos" / "car.mp4"

WINDOW_NAME = "Vision - Detection Filtering"

VEHICLE_CLASSES = [2, 3, 5, 7]

device = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

model = YOLO(str(MODEL_PATH))

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError("Cannot open video")

source_fps = cap.get(cv2.CAP_PROP_FPS)

if source_fps <= 0:
    source_fps = 30

frame_budget = 1000 / source_fps

vehicle_only = True
agnostic_nms = True
paused = False

cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)


def on_trackbar_change(value):
    pass


cv2.createTrackbar(
    "Confidence",
    WINDOW_NAME,
    25,
    100,
    on_trackbar_change
)

cv2.createTrackbar(
    "IoU",
    WINDOW_NAME,
    45,
    100,
    on_trackbar_change
)

frame = None

try:
    while True:
        frame_start = perf_counter()

        # Read next frame unless paused
        if not paused or frame is None:
            ret, frame = cap.read()

            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = cap.read()

                if not ret:
                    break

        # Read slider values
        confidence = max(
            0.01,
            cv2.getTrackbarPos(
                "Confidence",
                WINDOW_NAME
            ) / 100
        )

        iou = max(
            0.01,
            cv2.getTrackbarPos(
                "IoU",
                WINDOW_NAME
            ) / 100
        )

        classes = (
            VEHICLE_CLASSES
            if vehicle_only
            else None
        )

        start = perf_counter()

        results = model.predict(
            source=frame,
            device=device,
            conf=confidence,
            iou=iou,
            classes=classes,
            agnostic_nms=agnostic_nms,
            imgsz=640,
            verbose=False
        )

        prediction_ms = (
            perf_counter() - start
        ) * 1000

        result = results[0]
        display = result.plot()

        # Count detected objects by class
        counts = {}

        for box in result.boxes:
            class_id = int(box.cls.item())
            name = result.names[class_id]

            counts[name] = counts.get(name, 0) + 1

        summary = ", ".join(
            f"{name}: {count}"
            for name, count in counts.items()
        )

        lines = [
            f"Confidence: {confidence:.2f}",
            f"IoU: {iou:.2f}",
            f"Vehicle only: {vehicle_only}",
            f"Agnostic NMS: {agnostic_nms}",
            f"Prediction: {prediction_ms:.2f} ms",
            f"Objects: {len(result.boxes)}",
            summary or "No objects detected",
            f"Paused: {paused}"
        ]

        cv2.rectangle(
            display,
            (10, 10),
            (420, 235),
            (0, 0, 0),
            -1
        )

        for index, text in enumerate(lines):
            cv2.putText(
                display,
                text,
                (20, 35 + index * 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                1,
                cv2.LINE_AA
            )

        cv2.imshow(WINDOW_NAME, display)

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

        elif key == ord("v"):
            vehicle_only = not vehicle_only

        elif key == ord("n"):
            agnostic_nms = not agnostic_nms

        elif key == ord(" "):
            paused = not paused

        elif key == ord("r"):
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            frame = None

finally:
    cap.release()
    cv2.destroyAllWindows()

    print("Program closed")
