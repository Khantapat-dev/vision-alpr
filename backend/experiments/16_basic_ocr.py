
from pathlib import Path
from time import perf_counter

import cv2
import easyocr
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]

IMAGE_PATH = (
    BASE_DIR
    / "samples"
    / "output"
    / "plates"
    / "plate_001.jpg"
)

OCR_MODEL_DIR = BASE_DIR / "weights" / "easyocr"

OUTPUT_PATH = (
    BASE_DIR / "samples" / "output" / "ocr_detection.jpg"
)

LANGUAGES = ["th", "en"]

# Load plate image
image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(
        f"Image not found: {IMAGE_PATH}"
    )

# Initialize OCR Reader
print("Initializing EasyOCR...")

start = perf_counter()

reader = easyocr.Reader(
    LANGUAGES,
    gpu=False,
    model_storage_directory=str(OCR_MODEL_DIR),
    download_enabled=False
)

init_time = perf_counter() - start

# Run OCR
print("Reading license plate...")

start = perf_counter()

results = reader.readtext(
    image,
    detail=1,
    paragraph=False
)

ocr_time = (perf_counter() - start) * 1000

display = image.copy()

print("=" * 50)
print("Vision - Basic Thai OCR")
print("=" * 50)

print(f"Image size: {image.shape[1]}x{image.shape[0]}")
print(f"Initialization: {init_time:.2f} seconds")
print(f"OCR time: {ocr_time:.2f} ms")
print(f"Text regions: {len(results)}")

all_text = []

for index, (bbox, text, confidence) in enumerate(
    results,
    start=1
):

    all_text.append(text)

    print("-" * 50)
    print(f"Text #{index}")
    print(f"Text: {text}")
    print(f"Confidence: {confidence:.2%}")
    print(f"Bounding box: {bbox}")

    # Convert OCR coordinates to NumPy array
    points = np.array(
        bbox,
        dtype=np.int32
    ).reshape((-1, 1, 2))

    # Draw text bounding box
    cv2.polylines(
        display,
        [points],
        isClosed=True,
        color=(0, 255, 0),
        thickness=1
    )

print("=" * 50)
print("Combined text:")
print(" ".join(all_text))
print("=" * 50)

# Save annotated image
OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

if not cv2.imwrite(str(OUTPUT_PATH), display):
    raise RuntimeError("Cannot save OCR result")

print(f"Saved: {OUTPUT_PATH}")

# Enlarge for preview only
original_preview = cv2.resize(
    image,
    None,
    fx=4,
    fy=4,
    interpolation=cv2.INTER_CUBIC
)

ocr_preview = cv2.resize(
    display,
    None,
    fx=4,
    fy=4,
    interpolation=cv2.INTER_CUBIC
)

cv2.imshow("Original Plate", original_preview)
cv2.imshow("Vision - OCR Detection", ocr_preview)

cv2.waitKey(0)
cv2.destroyAllWindows()
