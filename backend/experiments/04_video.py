
from pathlib import Path

import cv2

BASE_DIR = Path(__file__).resolve().parents[2]
VIDEO_PATH = BASE_DIR / "samples" / "videos" / "car.mp4"

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

duration = total_frames / fps if fps > 0 else 0
delay = max(1, round(1000 / fps)) if fps > 0 else 33

print(f"Resolution: {width}x{height}")
print(f"FPS: {fps:.2f}")
print(f"Total frames: {total_frames}")
print(f"Duration: {duration:.2f} seconds")

try:
    while True:
        ret, frame = cap.read()

        if not ret:
            print("End of video or cannot read frame")
            break

        cv2.imshow("Vision - Video", frame)

        if cv2.waitKey(delay) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
