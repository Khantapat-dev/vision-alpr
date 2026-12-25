
from pathlib import Path
from time import perf_counter

import cv2
import easyocr
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_DIR = (
    BASE_DIR / "samples" / "output" / "preprocessing"
)

OUTPUT_DIR = (
    BASE_DIR / "samples" / "output" / "direct_recognition"
)

OCR_MODEL_DIR = BASE_DIR / "weights" / "easyocr"

GROUND_TRUTH_PLATE = "7ขฎ1971"
GROUND_TRUTH_PROVINCE = "กรุงเทพมหานคร"

VARIANTS = [
    "01_original",
    "02_upscaled",
    "06_sharpened",
    "08_adaptive"
]

WARMUP_ROUNDS = 2
BENCHMARK_ROUNDS = 3

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def normalize_text(text):
    return "".join(text.split())


def split_plate_regions(image):

    height, width = image.shape[:2]

    x1 = round(width * 0.04)
    x2 = round(width * 0.96)

    plate_top = round(height * 0.16)
    plate_bottom = round(height * 0.60)

    province_top = round(height * 0.60)
    province_bottom = round(height * 0.83)

    plate = image[
        plate_top:plate_bottom,
        x1:x2
    ].copy()

    province = image[
        province_top:province_bottom,
        x1:x2
    ].copy()

    return plate, province


def prepare_region(image):

    if image.size == 0:
        raise ValueError("Empty text region")

    if image.ndim == 3:

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

    # Ensure sufficient text height
    if image.shape[0] < 64:

        scale = 64 / image.shape[0]

        image = cv2.resize(
            image,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_CUBIC
        )

    # Add white border around text
    image = cv2.copyMakeBorder(
        image,
        8,
        8,
        8,
        8,
        cv2.BORDER_CONSTANT,
        value=255
    )

    return image


def recognize_region(reader, image):

    height, width = image.shape[:2]

    results = reader.recognize(
        image,
        horizontal_list=[
            [0, width, 0, height]
        ],
        free_list=[],
        detail=1,
        paragraph=False,
        reformat=False
    )

    if not results:
        return "", 0.0

    text = " ".join(
        item[1] for item in results
    )

    confidence = float(np.mean([
        item[2] for item in results
    ]))

    return text, confidence


def recognize_plate(reader, image):

    plate, province = split_plate_regions(image)

    plate = prepare_region(plate)
    province = prepare_region(province)

    plate_text, plate_conf = recognize_region(
        reader,
        plate
    )

    province_text, province_conf = recognize_region(
        reader,
        province
    )

    return {
        "plate_text": plate_text,
        "plate_confidence": plate_conf,
        "province_text": province_text,
        "province_confidence": province_conf
    }


print("Initializing EasyOCR...")

reader = easyocr.Reader(
    ["th", "en"],
    gpu=False,
    model_storage_directory=str(OCR_MODEL_DIR),
    download_enabled=False
)

print("=" * 65)
print("Vision - Direct Text Recognition")
print("=" * 65)

summaries = []

for name in VARIANTS:

    image_path = INPUT_DIR / f"{name}.png"

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    print("=" * 65)
    print(f"Method: {name}")
    print("=" * 65)

    # Save regions for inspection
    plate, province = split_plate_regions(image)

    plate_preview = prepare_region(plate)
    province_preview = prepare_region(province)

    cv2.imwrite(
        str(OUTPUT_DIR / f"{name}_plate.png"),
        plate_preview
    )

    cv2.imwrite(
        str(OUTPUT_DIR / f"{name}_province.png"),
        province_preview
    )

    # Warm-up both pipelines
    for _ in range(WARMUP_ROUNDS):

        reader.readtext(image)

        recognize_plate(
            reader,
            image
        )

    full_times = []
    direct_times = []
    predictions = []

    for _ in range(BENCHMARK_ROUNDS):

        # Full OCR pipeline
        start = perf_counter()

        reader.readtext(image)

        full_ms = (
            perf_counter() - start
        ) * 1000

        full_times.append(full_ms)

        # Direct recognition pipeline
        start = perf_counter()

        result = recognize_plate(
            reader,
            image
        )

        direct_ms = (
            perf_counter() - start
        ) * 1000

        direct_times.append(direct_ms)
        predictions.append(result)

    full_avg = float(np.mean(full_times))
    direct_avg = float(np.mean(direct_times))

    speedup = full_avg / direct_avg

    result = predictions[0]

    plate_correct = (
        normalize_text(result["plate_text"])
        == GROUND_TRUTH_PLATE
    )

    province_correct = (
        normalize_text(result["province_text"])
        == GROUND_TRUTH_PROVINCE
    )

    print(f"Plate: {result['plate_text']}")

    print(
        f"Plate confidence: "
        f"{result['plate_confidence']:.2%}"
    )

    print(f"Plate exact match: {plate_correct}")

    print(f"Province: {result['province_text']}")

    print(
        f"Province confidence: "
        f"{result['province_confidence']:.2%}"
    )

    print(
        f"Province exact match: "
        f"{province_correct}"
    )

    print("-" * 65)
    print(f"Full OCR: {full_avg:.2f} ms")
    print(f"Direct recognition: {direct_avg:.2f} ms")
    print(f"Speedup: {speedup:.2f}x")

    summaries.append({
        "method": name,
        "full_ms": full_avg,
        "direct_ms": direct_avg,
        "speedup": speedup
    })

print("=" * 75)
print("Performance Comparison")
print("=" * 75)

print(
    f"{'Method':<20}"
    f"{'Full OCR':>15}"
    f"{'Direct OCR':>15}"
    f"{'Speedup':>12}"
)

for item in summaries:

    print(
        f"{item['method']:<20}"
        f"{item['full_ms']:>12.2f} ms"
        f"{item['direct_ms']:>12.2f} ms"
        f"{item['speedup']:>11.2f}x"
    )

print("=" * 75)
print(f"Saved regions: {OUTPUT_DIR}")
print("Direct Recognition completed!")
