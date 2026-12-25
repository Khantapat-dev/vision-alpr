
from pathlib import Path
from time import perf_counter
from statistics import mean
from collections import defaultdict
import json

import cv2
from paddleocr import PaddleOCR

from evaluation_utils import (
    preprocess,
    extract_text_regions,
    evaluate_text,
    summarize
)

BASE_DIR = Path(__file__).resolve().parents[2]

DATASET_DIR = BASE_DIR / "datasets" / "ocr_evaluation"

CROP_DIR = DATASET_DIR / "crops"
CROP_REPORT = DATASET_DIR / "cropping_report.json"

OUTPUT_PATH = (
    BASE_DIR / "samples" / "output"
    / "paddle_evaluation.json"
)

DEVICE = "cpu"

WARMUP_ROUNDS = 3
BENCHMARK_ROUNDS = 5

METHODS = [
    "original",
    "sharpened"
]


def convert_paddle_results(results):

    regions = []

    for result in results:

        data = result.json["res"]

        for bbox, text, confidence in zip(
            data["rec_polys"],
            data["rec_texts"],
            data["rec_scores"]
        ):

            regions.append((
                bbox,
                text,
                float(confidence)
            ))

    return regions


def main():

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
    print("Vision - Multi-Plate PaddleOCR Evaluation")
    print("=" * 75)

    print(f"Device: {DEVICE}")
    print(f"Dataset: {len(dataset)} images")

    print("Initializing PaddleOCR...")

    start = perf_counter()

    ocr = PaddleOCR(
        lang="th",
        ocr_version="PP-OCRv5",
        device=DEVICE,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        enable_mkldnn=False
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

        if warmup_image.ndim == 2:

            warmup_image = cv2.cvtColor(
                warmup_image,
                cv2.COLOR_GRAY2BGR
            )

        for _ in range(WARMUP_ROUNDS):

            list(
                ocr.predict(input=warmup_image)
            )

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
                raise FileNotFoundError(image_path)

            processed = preprocess(
                image,
                method
            )

            # PaddleOCR expects a color image
            if processed.ndim == 2:

                processed = cv2.cvtColor(
                    processed,
                    cv2.COLOR_GRAY2BGR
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

                start = perf_counter()

                results = list(
                    ocr.predict(input=processed)
                )

                elapsed_ms = (
                    perf_counter() - start
                ) * 1000

                regions = convert_paddle_results(
                    results
                )

                extracted = extract_text_regions(
                    regions,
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
    print("PaddleOCR Evaluation Summary")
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
        "engine": "PaddleOCR",
        "ocr_version": "PP-OCRv5",
        "device": DEVICE,
        "detection_model": "PP-OCRv5_server_det",
        "recognition_model": "th_PP-OCRv5_mobile_rec",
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
    print("PaddleOCR Evaluation completed!")
    print("=" * 75)


if __name__ == "__main__":
    main()
