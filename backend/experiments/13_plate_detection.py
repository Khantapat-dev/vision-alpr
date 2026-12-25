
from pathlib import Path
from time import perf_counter

import cv2
import torch
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    BASE_DIR
    / "weights"
    / "license-plate-finetune-v1n.pt"
)

IMAGE_PATH = (
    BASE_DIR / "samples" / "images" / "car.jpg"
)

OUTPUT_PATH = (
    BASE_DIR / "samples" / "output" / "plate_detection.jpg"
)

CONFIDENCE = 0.65
IMAGE_SIZE = 640

device = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

print(f"Device: {device}")

# Validate model file
if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

# Load license plate model
model = YOLO(str(MODEL_PATH))

print(f"Model: {MODEL_PATH.name}")
print(f"Model classes: {model.names}")

# Load image
image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(
        f"Image not found: {IMAGE_PATH}"
    )

# Warm-up
for _ in range(3):
    model.predict(
        source=image,
        device=device,
        imgsz=IMAGE_SIZE,
        conf=CONFIDENCE,
        verbose=False
    )

if device == "mps":
    torch.mps.synchronize()

# Run detection
start = perf_counter()

results = model.predict(
    source=image,
    device=device,
    conf=CONFIDENCE,
    iou=0.45,
    imgsz=IMAGE_SIZE,
    verbose=False
)

if device == "mps":
    torch.mps.synchronize()

elapsed_ms = (
    perf_counter() - start
) * 1000

result = results[0]

print("=" * 50)
print("License Plate Detection")
print("=" * 50)

print(f"Total plates: {len(result.boxes)}")
print(f"Prediction time: {elapsed_ms:.2f} ms")

for index, box in enumerate(result.boxes, start=1):

    class_id = int(box.cls.item())
    class_name = result.names[class_id]
    confidence = float(box.conf.item())

    x1, y1, x2, y2 = map(
        int,
        box.xyxy[0].tolist()
    )

    width = x2 - x1
    height = y2 - y1

    print("-" * 50)
    print(f"Plate #{index}")
    print(f"Class: {class_name}")
    print(f"Confidence: {confidence:.2%}")
    print(f"Bounding box: ({x1}, {y1}, {x2}, {y2})")
    print(f"Plate size: {width}x{height}")

# Draw bounding boxes
annotated = result.plot()

# Save detection result
OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

if not cv2.imwrite(str(OUTPUT_PATH), annotated):
    raise RuntimeError("Cannot save detection image")

print("=" * 50)
print(f"Saved: {OUTPUT_PATH}")

# Display
cv2.imshow("Original Image", image)
cv2.imshow("Vision - License Plate Detection", annotated)

cv2.waitKey(0)
cv2.destroyAllWindows()
