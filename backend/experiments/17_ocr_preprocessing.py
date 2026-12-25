
from pathlib import Path

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]

IMAGE_PATH = (
    BASE_DIR
    / "samples"
    / "output"
    / "plates"
    / "plate_001.jpg"
)

OUTPUT_DIR = (
    BASE_DIR
    / "samples"
    / "output"
    / "preprocessing"
)

SCALE_FACTOR = 3

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(
        f"Image not found: {IMAGE_PATH}"
    )

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# 1. Original image
original = image.copy()

# 2. Upscaling
upscaled = cv2.resize(
    image,
    None,
    fx=SCALE_FACTOR,
    fy=SCALE_FACTOR,
    interpolation=cv2.INTER_CUBIC
)

# 3. Grayscale
gray = cv2.cvtColor(
    upscaled,
    cv2.COLOR_BGR2GRAY
)

# 4. CLAHE
clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)

enhanced = clahe.apply(gray)

# 5. Gaussian Blur
denoised = cv2.GaussianBlur(
    gray,
    (3, 3),
    0
)

# 6. Sharpening
kernel = np.array([
    [0, -1, 0],
    [-1, 5, -1],
    [0, -1, 0]
], dtype=np.float32)

sharpened = cv2.filter2D(
    gray,
    -1,
    kernel
)

# 7. Otsu Thresholding
otsu_value, otsu = cv2.threshold(
    denoised,
    0,
    255,
    cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

# 8. Adaptive Thresholding
adaptive = cv2.adaptiveThreshold(
    gray,
    255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY,
    31,
    5
)

# Collect all image variants
variants = {
    "01_original": original,
    "02_upscaled": upscaled,
    "03_grayscale": gray,
    "04_clahe": enhanced,
    "05_denoised": denoised,
    "06_sharpened": sharpened,
    "07_otsu": otsu,
    "08_adaptive": adaptive
}

print("=" * 60)
print("Vision - OCR Image Preprocessing")
print("=" * 60)

print(
    f"Original size: "
    f"{image.shape[1]}x{image.shape[0]}"
)

print(f"Scale factor: {SCALE_FACTOR}x")
print(f"Otsu threshold: {otsu_value:.2f}")

# Save images and create previews
previews = []

preview_width = 378
preview_height = 192

for name, processed in variants.items():

    output_path = OUTPUT_DIR / f"{name}.png"

    if not cv2.imwrite(
        str(output_path),
        processed
    ):
        raise RuntimeError(
            f"Cannot save: {output_path}"
        )

    height, width = processed.shape[:2]

    print("-" * 60)
    print(f"Method: {name}")
    print(f"Resolution: {width}x{height}")
    print(f"Saved: {output_path}")

    # Resize for display only
    preview = cv2.resize(
        processed,
        (preview_width, preview_height),
        interpolation=cv2.INTER_NEAREST
    )

    # Convert grayscale to BGR
    if preview.ndim == 2:
        preview = cv2.cvtColor(
            preview,
            cv2.COLOR_GRAY2BGR
        )

    # Add label area
    canvas = np.zeros(
        (preview_height + 35, preview_width, 3),
        dtype=np.uint8
    )

    canvas[35:, :] = preview

    cv2.putText(
        canvas,
        name,
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    previews.append(canvas)

# Build comparison grid: 2 columns x 4 rows
rows = []

for index in range(0, len(previews), 2):
    row = np.hstack([
        previews[index],
        previews[index + 1]
    ])

    rows.append(row)

comparison = np.vstack(rows)

comparison_path = OUTPUT_DIR / "comparison.png"

if not cv2.imwrite(
    str(comparison_path),
    comparison
):
    raise RuntimeError("Cannot save comparison")

print("=" * 60)
print(f"Total variants: {len(variants)}")
print(f"Comparison saved: {comparison_path}")
print("Preprocessing completed!")
print("=" * 60)

# Fit preview to MacBook screen
display = cv2.resize(
    comparison,
    None,
    fx=0.8,
    fy=0.8,
    interpolation=cv2.INTER_AREA
)

cv2.imshow(
    "Vision - OCR Preprocessing",
    display
)

cv2.waitKey(0)
cv2.destroyAllWindows()
