
from pathlib import Path
from time import perf_counter

import cv2
import torch
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = BASE_DIR / "weights" / "yolo11n.pt"
IMAGE_PATH = BASE_DIR / "samples" / "images" / "car.jpg"
OUTPUT_PATH = BASE_DIR / "samples" / "output" / "detection.jpg"

# Select device
device = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

print(f"Device: {device}")

# Load model
model = YOLO(str(MODEL_PATH))

# Load image
image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

# Start detection
start = perf_counter()

results = model.predict(
    source=image,
    device=device,
    conf=0.25,
    imgsz=640,
    verbose=False
)

elapsed_ms = (perf_counter() - start) * 1000

result = results[0]

print("=" * 50)
print("Detection Results")
print("=" * 50)

print(f"Total objects: {len(result.boxes)}")
print(f"Prediction time: {elapsed_ms:.2f} ms")

# Read detected objects
for index, box in enumerate(result.boxes, start=1):

    class_id = int(box.cls.item())
    class_name = result.names[class_id]
    confidence = float(box.conf.item())

    x1, y1, x2, y2 = map(
        int,
        box.xyxy[0].tolist()
    )

    print("-" * 50)
    print(f"Object #{index}")
    print(f"Class: {class_name}")
    print(f"Confidence: {confidence:.2%}")
    print(f"Bounding box: ({x1}, {y1}, {x2}, {y2})")

# Draw detection results
annotated = result.plot()

# Save result
OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

if not cv2.imwrite(str(OUTPUT_PATH), annotated):
    raise RuntimeError("Cannot save detection image")

print("=" * 50)
print(f"Saved: {OUTPUT_PATH}")

# Display images
cv2.imshow("Original Image", image)
cv2.imshow("Vision - YOLO Detection", annotated)

cv2.waitKey(0)
cv2.destroyAllWindows()
