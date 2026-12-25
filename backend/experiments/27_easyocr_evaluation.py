
from pathlib import Path
from time import perf_counter
from statistics import mean
from collections import defaultdict
import json
import unicodedata

import cv2
import numpy as np
import torch
import easyocr

BASE_DIR = Path(__file__).resolve().parents[2]

DATASET_DIR = BASE_DIR / "datasets" / "ocr_evaluation"

CROP_DIR = DATASET_DIR / "crops"
CROP_REPORT = DATASET_DIR / "cropping_report.json"

OUTPUT_PATH = (
    BASE_DIR / "samples" / "output"
    / "easyocr_evaluation.json"
)

MODEL_DIR = BASE_DIR / "weights" / "easyocr"

DEVICE = "mps"
WARMUP_ROUNDS = 3
BENCHMARK_ROUNDS = 5

METHODS = [
    "original",
    "sharpened"
]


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


def preprocess(image, method):

    if method == "original":
        return image.copy()

    if method == "sharpened":

        upscaled = cv2.resize(
            image,
            None,
            fx=3,
            fy=3,
            interpolation=cv2.INTER_CUBIC
        )

        gray = cv2.cvtColor(
            upscaled,
            cv2.COLOR_BGR2GRAY
        )

        kernel = np.array([
            [0, -1, 0],
            [-1, 5, -1],
            [0, -1, 0]
        ])

        return cv2.filter2D(
            gray,
            -1,
            kernel
        )

    raise ValueError(
        f"Unknown preprocessing: {method}"
    )


def extract_text_regions(results, image_height):

    plate_regions = []
    province_regions = []
    ignored_regions = []
    raw_regions = []

    for bbox, text, confidence in results:

        points = np.asarray(bbox)

        center_x = float(
            np.mean(points[:, 0])
        )

        center_y = float(
            np.mean(points[:, 1])
        )

        relative_y = center_y / image_height

        region = {
            "text": text,
            "confidence": float(confidence),
            "bbox": points.tolist(),
            "center_x": center_x,
            "relative_y": relative_y
        }

        raw_regions.append(region)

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

        return normalize_text(text), confidence

    plate, plate_confidence = combine_regions(
        plate_regions
    )

    province, province_confidence = combine_regions(
        province_regions
    )

    return {
        "plate": plate,
        "province": province,
        "plate_confidence": plate_confidence,
        "province_confidence": province_confidence,
        "raw_regions": raw_regions,
        "ignored_regions": ignored_regions
    }


def synchronize():

    if DEVICE == "mps":
        torch.mps.synchronize()


def summarize(records):

    if not records:
        return {}

    predictions = [
        prediction
        for record in records
        for prediction in record["predictions"]
    ]

    plate_exact = sum(
        item["plate_evaluation"]["exact_match"]
        for item in predictions
    )

    province_exact = sum(
        item["province_evaluation"]["exact_match"]
        for item in predictions
    )

    plate_errors = sum(
        item["plate_evaluation"]["edit_distance"]
        for item in predictions
    )

    plate_characters = sum(
        len(item["plate_evaluation"]["ground_truth"])
        for item in predictions
    )

    province_errors = sum(
        item["province_evaluation"]["edit_distance"]
        for item in predictions
    )

    province_characters = sum(
        len(item["province_evaluation"]["ground_truth"])
        for item in predictions
    )

    times = [
        item["latency_ms"]
        for item in predictions
    ]

    return {
        "total_images": len(records),
        "total_predictions": len(predictions),
        "plate_exact_matches": plate_exact,
        "plate_exact_match_rate": (
            plate_exact / len(predictions)
        ),
        "province_exact_match_rate": (
            province_exact / len(predictions)
        ),
        "plate_cer": (
            plate_errors / plate_characters
        ),
        "province_cer": (
            province_errors / province_characters
        ),
        "average_ms": mean(times),
        "p95_ms": float(
            np.percentile(times, 95)
        )
    }


def main():

    if not torch.backends.mps.is_available():

        raise RuntimeError(
            "MPS is not available."
        )

    crop_report = json.loads(
        CROP_REPORT.read_text(encoding="utf-8")
    )

    dataset = [
        item
        for item in crop_report["records"]
        if item["status"] == "success"
    ]

    if not dataset:
        raise ValueError("No successful crops.")

    print("=" * 75)
    print("Vision - Multi-Plate EasyOCR Evaluation")
    print("=" * 75)

    print(f"Device: {DEVICE}")
    print(f"Dataset: {len(dataset)} images")

    print("Initializing EasyOCR...")

    start = perf_counter()

    reader = easyocr.Reader(
        ["th", "en"],
        gpu=DEVICE,
        quantize=False,
        model_storage_directory=str(MODEL_DIR),
        download_enabled=False
    )

    initialization_seconds = (
        perf_counter() - start
    )

    print(
        f"Initialization: "
        f"{initialization_seconds:.2f} seconds"
    )

    all_results = []

    for method in METHODS:

        print("=" * 75)
        print(f"Method: {method}")
        print("=" * 75)

        # Warm-up
        first_image = cv2.imread(
            str(
                CROP_DIR
                / dataset[0]["crop_filename"]
            )
        )

        if first_image is None:
            raise FileNotFoundError(
                dataset[0]["crop_filename"]
            )

        warmup_image = preprocess(
            first_image,
            method
        )

        for _ in range(WARMUP_ROUNDS):

            reader.readtext(
                warmup_image,
                detail=1,
                paragraph=False
            )

        synchronize()

        method_results = []

        for index, item in enumerate(
            dataset,
            start=1
        ):

            image_path = (
                CROP_DIR
                / item["crop_filename"]
            )

            image = cv2.imread(str(image_path))

            if image is None:

                raise FileNotFoundError(
                    image_path
                )

            processed = preprocess(
                image,
                method
            )

            image_height = processed.shape[0]

            predictions = []

            print("-" * 75)
            print(
                f"Image [{index}/{len(dataset)}]: "
                f"{item['id']}"
            )

            print(f"Condition: {item['condition']}")
            print(f"Expected plate: {item['plate']}")
            print(
                f"Expected province: "
                f"{item['province']}"
            )

            for _ in range(BENCHMARK_ROUNDS):

                synchronize()

                start = perf_counter()

                results = reader.readtext(
                    processed,
                    detail=1,
                    paragraph=False
                )

                synchronize()

                elapsed_ms = (
                    perf_counter() - start
                ) * 1000

                extracted = extract_text_regions(
                    results,
                    image_height
                )

                plate_evaluation = evaluate_text(
                    extracted["plate"],
                    item["plate"]
                )

                province_evaluation = evaluate_text(
                    extracted["province"],
                    item["province"]
                )

                predictions.append({
                    **extracted,
                    "plate_evaluation": plate_evaluation,
                    "province_evaluation": province_evaluation,
                    "latency_ms": elapsed_ms
                })

            first = predictions[0]

            average_ms = mean(
                prediction["latency_ms"]
                for prediction in predictions
            )

            exact_match_rate = mean(
                prediction["plate_evaluation"]["exact_match"]
                for prediction in predictions
            )

            record = {
                "id": item["id"],
                "filename": item["crop_filename"],
                "condition": item["condition"],
                "method": method,
                "ground_truth_plate": item["plate"],
                "ground_truth_province": item["province"],
                "predicted_plate": first["plate"],
                "predicted_province": first["province"],
                "plate_confidence": first["plate_confidence"],
                "plate_exact_match_rate": exact_match_rate,
                "average_ms": average_ms,
                "predictions": predictions
            }

            method_results.append(record)

            print(
                f"Predicted plate: "
                f"{first['plate']}"
            )

            print(
                f"Predicted province: "
                f"{first['province']}"
            )

            print(
                f"Plate confidence: "
                f"{first['plate_confidence']:.2%}"
            )

            print(
                f"Plate score: "
                f"{first['plate_evaluation']['score']:.2%}"
            )

            print(
                f"Exact match rate: "
                f"{exact_match_rate:.2%}"
            )

            print(
                f"Average latency: "
                f"{average_ms:.2f} ms"
            )

            if exact_match_rate == 1.0:
                print("[PASS]")
            else:
                print("[MISMATCH]")

        grouped = defaultdict(list)

        for record in method_results:

            grouped[
                record["condition"]
            ].append(record)

        condition_summary = {
            condition: summarize(records)
            for condition, records
            in grouped.items()
        }

        all_results.append({
            "method": method,
            "summary": summarize(method_results),
            "condition_summary": condition_summary,
            "records": method_results
        })

    print("=" * 75)
    print("EasyOCR Evaluation Summary")
    print("=" * 75)

    print(
        f"{'Method':<15}"
        f"{'Plate Exact':>14}"
        f"{'Province Exact':>17}"
        f"{'Plate CER':>12}"
        f"{'Avg ms':>12}"
    )

    for result in all_results:

        summary = result["summary"]

        print(
            f"{result['method']:<15}"
            f"{summary['plate_exact_match_rate']:>14.2%}"
            f"{summary['province_exact_match_rate']:>17.2%}"
            f"{summary['plate_cer']:>12.2%}"
            f"{summary['average_ms']:>12.2f}"
        )

    report = {
        "engine": "EasyOCR",
        "device": DEVICE,
        "quantize": False,
        "dataset_size": len(dataset),
        "warmup_rounds": WARMUP_ROUNDS,
        "benchmark_rounds": BENCHMARK_ROUNDS,
        "initialization_seconds": initialization_seconds,
        "results": all_results
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT_PATH.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )

    print("=" * 75)
    print(f"Saved: {OUTPUT_PATH}")
    print("EasyOCR Evaluation completed!")
    print("=" * 75)


if __name__ == "__main__":
    main()
