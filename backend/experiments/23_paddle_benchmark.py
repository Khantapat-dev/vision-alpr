
from pathlib import Path
from time import perf_counter
from statistics import mean, median
import json
import unicodedata

import cv2
import numpy as np
from paddleocr import PaddleOCR

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_DIR = (
    BASE_DIR / "samples" / "output" / "preprocessing"
)

OUTPUT_PATH = (
    BASE_DIR / "samples" / "output"
    / "paddle_benchmark.json"
)

GROUND_TRUTH_PLATE = "7ขฎ1971"
GROUND_TRUTH_PROVINCE = "กรุงเทพมหานคร"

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

WARMUP_ROUNDS = 3
BENCHMARK_ROUNDS = 5


def normalize_text(text):

    text = unicodedata.normalize("NFC", text)

    return "".join(text.split())


def levenshtein_distance(source, target):

    previous = list(range(len(target) + 1))

    for i, source_char in enumerate(source, start=1):

        current = [i]

        for j, target_char in enumerate(target, start=1):

            insertion = current[j - 1] + 1
            deletion = previous[j] + 1

            substitution = (
                previous[j - 1]
                + (source_char != target_char)
            )

            current.append(
                min(insertion, deletion, substitution)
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
        "score": max(0.0, 1.0 - cer),
        "exact_match": prediction == ground_truth
    }


def extract_text_regions(results, image_height):

    plate_regions = []
    province_regions = []
    ignored_regions = []

    for result in results:

        data = result.json["res"]

        for text, confidence, polygon in zip(
            data["rec_texts"],
            data["rec_scores"],
            data["rec_polys"]
        ):

            points = np.asarray(polygon)

            center_x = float(np.mean(points[:, 0]))
            center_y = float(np.mean(points[:, 1]))

            relative_y = center_y / image_height

            region = {
                "text": text,
                "confidence": float(confidence),
                "center_x": center_x,
                "relative_y": relative_y
            }

            if relative_y < 0.60:

                plate_regions.append(region)

            elif relative_y < 0.83:

                province_regions.append(region)

            else:

                ignored_regions.append(region)

    def combine_regions(regions):

        if not regions:
            return "", 0.0

        regions.sort(
            key=lambda item: item["center_x"]
        )

        text = "".join(
            item["text"] for item in regions
        )

        confidence = mean(
            item["confidence"] for item in regions
        )

        return text, confidence

    plate, plate_confidence = combine_regions(
        plate_regions
    )

    province, province_confidence = combine_regions(
        province_regions
    )

    return {
        "plate": plate,
        "plate_confidence": plate_confidence,
        "province": province,
        "province_confidence": province_confidence,
        "ignored_regions": ignored_regions
    }


print("Initializing PaddleOCR...")

ocr = PaddleOCR(
    lang="th",
    ocr_version="PP-OCRv5",
    device="cpu",
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
    enable_mkldnn=False
)

print("=" * 75)
print("Vision - PaddleOCR Preprocessing Benchmark")
print("=" * 75)

print(f"Ground truth plate: {GROUND_TRUTH_PLATE}")
print(f"Ground truth province: {GROUND_TRUTH_PROVINCE}")
print(f"Warm-up rounds: {WARMUP_ROUNDS}")
print(f"Benchmark rounds: {BENCHMARK_ROUNDS}")

summaries = []

for name in VARIANTS:

    image_path = INPUT_DIR / f"{name}.png"

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(image_path)

    image_height = image.shape[0]

    print("=" * 75)
    print(f"Method: {name}")
    print("=" * 75)

    # Warm-up
    for _ in range(WARMUP_ROUNDS):

        list(ocr.predict(input=image))

    times = []
    predictions = []

    # Benchmark
    for index in range(BENCHMARK_ROUNDS):

        start = perf_counter()

        results = list(
            ocr.predict(input=image)
        )

        elapsed_ms = (
            perf_counter() - start
        ) * 1000

        times.append(elapsed_ms)

        extracted = extract_text_regions(
            results,
            image_height
        )

        plate_evaluation = evaluate_text(
            extracted["plate"],
            GROUND_TRUTH_PLATE
        )

        province_evaluation = evaluate_text(
            extracted["province"],
            GROUND_TRUTH_PROVINCE
        )

        predictions.append({
            **extracted,
            "plate_evaluation": plate_evaluation,
            "province_evaluation": province_evaluation
        })

        print(
            f"Round {index + 1}: "
            f"{elapsed_ms:.2f} ms"
        )

    plate_score = mean(
        item["plate_evaluation"]["score"]
        for item in predictions
    )

    province_score = mean(
        item["province_evaluation"]["score"]
        for item in predictions
    )

    exact_match_rate = mean(
        item["plate_evaluation"]["exact_match"]
        for item in predictions
    )

    plate_confidence = mean(
        item["plate_confidence"]
        for item in predictions
    )

    province_confidence = mean(
        item["province_confidence"]
        for item in predictions
    )

    first_prediction = predictions[0]

    summary = {
        "method": name,
        "plate": first_prediction["plate"],
        "province": first_prediction["province"],
        "plate_score": plate_score,
        "province_score": province_score,
        "plate_confidence": plate_confidence,
        "province_confidence": province_confidence,
        "exact_match_rate": exact_match_rate,
        "average_ms": mean(times),
        "median_ms": median(times),
        "p95_ms": float(np.percentile(times, 95)),
        "times_ms": times,
        "predictions": predictions
    }

    summaries.append(summary)

    print("-" * 75)
    print(f"Plate: {summary['plate']}")
    print(f"Province: {summary['province']}")

    print(
        f"Plate confidence: "
        f"{plate_confidence:.2%}"
    )

    print(
        f"Province confidence: "
        f"{province_confidence:.2%}"
    )

    print(f"Plate score: {plate_score:.2%}")
    print(f"Province score: {province_score:.2%}")
    print(f"Exact match rate: {exact_match_rate:.2%}")
    print(f"Average time: {mean(times):.2f} ms")


# Rank methods
ranked = sorted(
    summaries,
    key=lambda item: (
        -item["exact_match_rate"],
        -item["plate_score"],
        -item["province_score"],
        item["average_ms"]
    )
)

print("=" * 95)
print("PaddleOCR Benchmark Ranking")
print("=" * 95)

print(
    f"{'Rank':<6}"
    f"{'Method':<20}"
    f"{'Plate':>12}"
    f"{'Province':>12}"
    f"{'Exact':>12}"
    f"{'Confidence':>14}"
    f"{'Avg ms':>12}"
)

for index, item in enumerate(ranked, start=1):

    print(
        f"{index:<6}"
        f"{item['method']:<20}"
        f"{item['plate_score']:>12.2%}"
        f"{item['province_score']:>12.2%}"
        f"{item['exact_match_rate']:>12.2%}"
        f"{item['plate_confidence']:>14.2%}"
        f"{item['average_ms']:>12.2f}"
    )

best = ranked[0]

print("=" * 95)
print(f"Best method: {best['method']}")
print(f"Plate: {best['plate']}")
print(f"Province: {best['province']}")
print(f"Plate score: {best['plate_score']:.2%}")
print(f"Province score: {best['province_score']:.2%}")
print(f"Average time: {best['average_ms']:.2f} ms")
print("=" * 95)

report = {
    "engine": "PaddleOCR",
    "ocr_version": "PP-OCRv5",
    "device": "cpu",
    "detection_model": "PP-OCRv5_server_det",
    "recognition_model": "th_PP-OCRv5_mobile_rec",
    "ground_truth": {
        "plate": GROUND_TRUTH_PLATE,
        "province": GROUND_TRUTH_PROVINCE
    },
    "warmup_rounds": WARMUP_ROUNDS,
    "benchmark_rounds": BENCHMARK_ROUNDS,
    "best_method": best["method"],
    "results": ranked
}

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

with OUTPUT_PATH.open("w", encoding="utf-8") as file:

    json.dump(
        report,
        file,
        indent=4,
        ensure_ascii=False
    )

print(f"Saved: {OUTPUT_PATH}")
print("PaddleOCR Benchmark completed!")
