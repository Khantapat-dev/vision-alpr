
from pathlib import Path

import cv2

BASE_DIR = Path(__file__).resolve().parents[2]

IMAGE_PATH = BASE_DIR / "samples" / "images" / "car.jpg"
OUTPUT_DIR = BASE_DIR / "samples" / "output"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

# Select license plate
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

# Crop license plate
plate = image[y:y + h, x:x + w].copy()

# Resize license plate
resized = cv2.resize(
    plate,
    None,
    fx=3,
    fy=3,
    interpolation=cv2.INTER_CUBIC
)

# Convert to grayscale
gray = cv2.cvtColor(
    resized,
    cv2.COLOR_BGR2GRAY
)

# Convert to binary image
_, binary = cv2.threshold(
    gray,
    0,
    255,
    cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

# Save processed images
outputs = {
    "plate.jpg": plate,
    "plate_resized.png": resized,
    "plate_gray.png": gray,
    "plate_binary.png": binary
}

for filename, output in outputs.items():
    path = OUTPUT_DIR / filename

    if not cv2.imwrite(str(path), output):
        raise RuntimeError(f"Cannot save image: {path}")

    print(f"Saved: {filename}")

print(f"Original shape: {image.shape}")
print(f"Plate shape: {plate.shape}")
print(f"Resized shape: {resized.shape}")

# Display results
cv2.imshow("Cropped Plate", plate)
cv2.imshow("Resized Plate", resized)
cv2.imshow("Grayscale Plate", gray)
cv2.imshow("Binary Plate", binary)

cv2.waitKey(0)
cv2.destroyAllWindows()
