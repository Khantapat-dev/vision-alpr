
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    BASE_DIR / "weights" / "license-plate-finetune-v1n.pt"
)

IMAGE_PATH = BASE_DIR / "samples" / "images" / "car.jpg"
OUTPUT_DIR = BASE_DIR / "samples" / "output" / "plates"

# Configuration
CONFIDENCE = 0.65
IMAGE_SIZE = 640

MIN_WIDTH = 40
MIN_HEIGHT = 15

MIN_ASPECT_RATIO = 1.0
MAX_ASPECT_RATIO = 6.0

PADDING_RATIO = 0.05

device = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

model = YOLO(str(MODEL_PATH))

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def validate_geometry(x1, y1, x2, y2):
    width = x2 - x1
    height = y2 - y1

    if width < MIN_WIDTH or height < MIN_HEIGHT:
        return False, "Plate too small"

    aspect_ratio = width / height

    if not MIN_ASPECT_RATIO <= aspect_ratio <= MAX_ASPECT_RATIO:
        return False, "Invalid aspect ratio"

    return True, "Valid"


def crop_plate(image, x1, y1, x2, y2):
    image_height, image_width = image.shape[:2]

    width = x2 - x1
    height = y2 - y1

    padding_x = round(width * PADDING_RATIO)
    padding_y = round(height * PADDING_RATIO)

    # Prevent coordinates outside the image
    x1 = max(0, x1 - padding_x)
    y1 = max(0, y1 - padding_y)

    x2 = min(image_width, x2 + padding_x)
    y2 = min(image_height, y2 + padding_y)

    return image[y1:y2, x1:x2].copy()


def calculate_sharpness(image):
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    return float(
        cv2.Laplacian(gray, cv2.CV_64F).var()
    )


# License plate detection
results = model.predict(
    source=image,
    device=device,
    conf=CONFIDENCE,
    imgsz=IMAGE_SIZE,
    verbose=False
)

result = results[0]

display = image.copy()

accepted_count = 0
rejected_count = 0

print("=" * 50)
print("Vision - Automatic Plate Cropping")
print("=" * 50)

for box in result.boxes:

    confidence = float(box.conf.item())

    x1, y1, x2, y2 = map(
        int,
        box.xyxy[0].tolist()
    )

    width = x2 - x1
    height = y2 - y1

    valid, reason = validate_geometry(
        x1, y1, x2, y2
    )

    if not valid:
        rejected_count += 1
        print(f"Rejected: {reason}")
        continue

    plate = crop_plate(
        image,
        x1, y1, x2, y2
    )

    if plate.size == 0:
        rejected_count += 1
        continue

    accepted_count += 1

    sharpness = calculate_sharpness(plate)

    output_path = (
        OUTPUT_DIR / f"plate_{accepted_count:03d}.jpg"
    )

    if not cv2.imwrite(str(output_path), plate):
        raise RuntimeError(f"Cannot save: {output_path}")

    print("-" * 50)
    print(f"Plate #{accepted_count}")
    print(f"Confidence: {confidence:.2%}")
    print(f"Original size: {width}x{height}")
    print(f"Crop size: {plate.shape[1]}x{plate.shape[0]}")
    print(f"Aspect ratio: {width / height:.2f}")
    print(f"Sharpness: {sharpness:.2f}")
    print(f"Saved: {output_path}")

    # Draw accepted bounding box
    cv2.rectangle(
        display,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

    cv2.putText(
        display,
        f"Plate {confidence:.2f}",
        (x1, max(15, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 0),
        2
    )

    # Enlarge for preview only
    preview = cv2.resize(
        plate,
        None,
        fx=3,
        fy=3,
        interpolation=cv2.INTER_CUBIC
    )

    cv2.imshow(
        f"Plate #{accepted_count}",
        preview
    )

print("=" * 50)
print(f"Total detections: {len(result.boxes)}")
print(f"Accepted: {accepted_count}")
print(f"Rejected: {rejected_count}")
print("=" * 50)

cv2.imshow("Vision - Plate Cropping", display)

cv2.waitKey(0)
cv2.destroyAllWindows()
