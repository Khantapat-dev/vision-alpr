
from pathlib import Path

import cv2

BASE_DIR = Path(__file__).resolve().parents[2]
IMAGE_PATH = BASE_DIR / "samples" / "images" / "car.jpg"

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

# Select license plate using mouse
x, y, w, h = cv2.selectROI(
    "Select License Plate",
    image,
    showCrosshair=True,
    fromCenter=False
)

cv2.destroyAllWindows()

if w == 0 or h == 0:
    print("No region selected")
    raise SystemExit(0)

# Convert ROI to bounding box coordinates
x1, y1 = x, y
x2, y2 = x + w, y + h

print(f"Bounding box: ({x1}, {y1}, {x2}, {y2})")
print(f"Width: {w}")
print(f"Height: {h}")

# Copy original image
display = image.copy()

# Draw bounding box
cv2.rectangle(
    display,
    (x1, y1),
    (x2, y2),
    (0, 255, 0),
    2
)

# Draw label
cv2.putText(
    display,
    "License Plate",
    (x1, max(25, y1 - 10)),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.7,
    (0, 255, 0),
    2
)

cv2.imshow("Vision - Bounding Box", display)

cv2.waitKey(0)
cv2.destroyAllWindows()
