
from pathlib import Path
from time import perf_counter
import json
import unicodedata

import cv2
import easyocr
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_DIR = (
    BASE_DIR / "samples" / "output" / "preprocessing"
)

OUTPUT_PATH = (
    BASE_DIR / "samples" / "output" / "ocr_benchmark.json"
)

OCR_MODEL_DIR = BASE_DIR / "weights" / "easyocr"

LANGUAGES = ["th", "en"]

GROUND_TRUTH_PLATE = "7ขฎ1971"
GROUND_TRUTH_PROVINCE = "กรุงเทพมหานคร"

WARMUP_ROUNDS = 3
BENCHMARK_ROUNDS = 5

VARIANTS = [
    "01_original",
    "02_upscaled",
    "03_grayscale",
    "04_clahe",
    "05_denoised",
    "06_sharpened",
    "07_otsu",
    "08_adaptive"
]


def normalize_text(text):
    text = unicodedata.normalize("NFC", text)
    return "".join(text.split())


def levenshtein_distance(source, target):

    previous = list(range(len(target) + 1))

    for i, source_char in enumerate(source, start=1):

        current = [i]

        for j, target_char in enumerate(target, start=1):

            cost = 0 if source_char == target_char else 1

            deletion = previous[j] + 1
            insertion = current[j - 1] + 1
            substitution = previous[j - 1] + cost

            current.append(
                min(deletion, insertion, substitution)
            )

        previous = current

    return previous[-1]


def evaluate_text(prediction, ground_truth):

    prediction = normalize_text(prediction)
    ground_truth = normalize_text(ground_truth)

    distance = levenshtein_distance(
        prediction,
        ground_truth
    )

    cer = distance / len(ground_truth)

    return {
        "prediction": prediction,
        "ground_truth": ground_truth,
        "edit_distance": distance,
        "cer": cer,
        "character_score": max(0.0, 1.0 - cer),
        "exact_match": prediction == ground_truth
    }


def extract_text_regions(results, image_height):

    plate_regions = []
    province_regions = []

    for bbox, text, confidence in results:

        center_x = sum(
            point[0] for point in bbox
        ) / len(bbox)

        center_y = sum(
            point[1] for point in bbox
        ) / len(bbox)

        relative_y = center_y / image_height

        region = {
            "text": text,
            "confidence": float(confidence),
            "center_x": float(center_x)
        }

        # Upper section: license plate number
        if relative_y < 0.60:
            plate_regions.append(region)

        # Middle-lower section: province
        elif relative_y < 0.83:
            province_regions.append(region)

        # Ignore bottom frame / dealer logo


    def combine(regions):

        if not regions:
            return "", 0.0

        regions.sort(
            key=lambda region: region["center_x"]
        )

        text = " ".join(
            region["text"] for region in regions
        )

        confidence = float(np.mean([
            region["confidence"]
            for region in regions
        ]))

        return text, confidence

    plate_text, plate_conf = combine(plate_regions)

    province_text, province_conf = combine(
        province_regions
    )

    return {
        "plate_text": plate_text,
        "plate_confidence": plate_conf,
        "province_text": province_text,
        "province_confidence": province_conf
    }


print("Initializing EasyOCR...")

reader = easyocr.Reader(
    LANGUAGES,
    gpu=False,
    model_storage_directory=str(OCR_MODEL_DIR),
    download_enabled=False
)

print("=" * 60)
print("Vision - OCR Benchmark")
print("=" * 60)

print(f"Ground truth plate: {GROUND_TRUTH_PLATE}")
print(f"Ground truth province: {GROUND_TRUTH_PROVINCE}")
print(f"Warm-up rounds: {WARMUP_ROUNDS}")
print(f"Benchmark rounds: {BENCHMARK_ROUNDS}")

benchmark_results = []

for name in VARIANTS:

    image_path = INPUT_DIR / f"{name}.png"

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    print("=" * 60)
    print(f"Method: {name}")
    print("=" * 60)

    # Warm-up for each image variant
    for _ in range(WARMUP_ROUNDS):

        reader.readtext(
            image,
            detail=1,
            paragraph=False
        )

    times = []
    predictions = []

    for index in range(BENCHMARK_ROUNDS):

        start = perf_counter()

        results = reader.readtext(
            image,
            detail=1,
            paragraph=False
        )

        elapsed_ms = (
            perf_counter() - start
        ) * 1000

        times.append(elapsed_ms)

        extracted = extract_text_regions(
            results,
            image.shape[0]
        )

        plate_metrics = evaluate_text(
            extracted["plate_text"],
            GROUND_TRUTH_PLATE
        )

        province_metrics = evaluate_text(
            extracted["province_text"],
            GROUND_TRUTH_PROVINCE
        )

        predictions.append({
            **extracted,
            "plate_metrics": plate_metrics,
            "province_metrics": province_metrics,
            "time_ms": elapsed_ms,
            "raw_text": [
                {
                    "text": text,
                    "confidence": float(confidence)
                }
                for _, text, confidence in results
            ]
        })

        print(
            f"Round {index + 1}: "
            f"{elapsed_ms:.2f} ms"
        )

    first = predictions[0]

    plate_score = float(np.mean([
        p["plate_metrics"]["character_score"]
        for p in predictions
    ]))

    province_score = float(np.mean([
        p["province_metrics"]["character_score"]
        for p in predictions
    ]))

    plate_exact_rate = float(np.mean([
        p["plate_metrics"]["exact_match"]
        for p in predictions
    ]))

    avg_ms = float(np.mean(times))

    summary = {
        "method": name,
        "plate_text": first["plate_text"],
        "province_text": first["province_text"],
        "plate_confidence": float(np.mean([
            p["plate_confidence"]
            for p in predictions
        ])),
        "province_confidence": float(np.mean([
            p["province_confidence"]
            for p in predictions
        ])),
        "plate_score": plate_score,
        "province_score": province_score,
        "plate_exact_rate": plate_exact_rate,
        "average_ms": avg_ms,
        "median_ms": float(np.median(times)),
        "predictions": predictions
    }

    benchmark_results.append(summary)

    print("-" * 60)
    print(f"Plate: {summary['plate_text']}")
    print(f"Province: {summary['province_text']}")
    print(f"Plate score: {plate_score:.2%}")
    print(f"Province score: {province_score:.2%}")
    print(f"Exact match rate: {plate_exact_rate:.2%}")
    print(f"Average time: {avg_ms:.2f} ms")

# Rank by plate accuracy, province accuracy and speed
ranked = sorted(
    benchmark_results,
    key=lambda item: (
        -item["plate_exact_rate"],
        -item["plate_score"],
        -item["province_score"],
        item["average_ms"]
    )
)

print("=" * 85)
print("OCR Benchmark Ranking")
print("=" * 85)

print(
    f"{'Rank':<6}"
    f"{'Method':<20}"
    f"{'Plate Score':>14}"
    f"{'Province':>12}"
    f"{'Exact Match':>14}"
    f"{'Avg ms':>12}"
)

for index, item in enumerate(ranked, start=1):

    print(
        f"{index:<6}"
        f"{item['method']:<20}"
        f"{item['plate_score']:>13.2%}"
        f"{item['province_score']:>12.2%}"
        f"{item['plate_exact_rate']:>14.2%}"
        f"{item['average_ms']:>12.2f}"
    )

best = ranked[0]

print("=" * 85)
print(f"Best method: {best['method']}")
print(f"Plate: {best['plate_text']}")
print(f"Province: {best['province_text']}")
print(f"Plate score: {best['plate_score']:.2%}")
print(f"Province score: {best['province_score']:.2%}")

report = {
    "engine": "EasyOCR",
    "device": "cpu",
    "ground_truth": {
        "plate": GROUND_TRUTH_PLATE,
        "province": GROUND_TRUTH_PROVINCE
    },
    "warmup_rounds": WARMUP_ROUNDS,
    "benchmark_rounds": BENCHMARK_ROUNDS,
    "best_method": best["method"],
    "results": ranked
}

with OUTPUT_PATH.open("w", encoding="utf-8") as file:

    json.dump(
        report,
        file,
        indent=4,
        ensure_ascii=False
    )

print("=" * 85)
print(f"Saved: {OUTPUT_PATH}")
print("OCR Benchmark completed!")
