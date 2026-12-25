
from pathlib import Path
from statistics import mean
from time import perf_counter
from collections import Counter
import json

from app.core.normalization import (
    normalize_plate,
    normalize_province
)

from app.core.province_correction import (
    correct_province
)

from app.core.text_similarity import (
    levenshtein_distance
)


BASE_DIR = Path(__file__).resolve().parents[2]

OUTPUT_DIR = BASE_DIR / "samples" / "output"

INPUT_REPORTS = [
    OUTPUT_DIR / "easyocr_evaluation.json",
    OUTPUT_DIR / "paddle_evaluation.json"
]

OUTPUT_PATH = (
    OUTPUT_DIR / "normalized_evaluation.json"
)


def evaluate_text(
    prediction: str,
    ground_truth: str
) -> dict:

    distance = levenshtein_distance(
        prediction,
        ground_truth
    )

    return {
        "prediction": prediction,
        "ground_truth": ground_truth,
        "edit_distance": distance,
        "exact_match": prediction == ground_truth,
        "cer": (
            distance / len(ground_truth)
            if ground_truth else None
        )
    }


def evaluate_prediction(
    prediction: dict,
    expected_plate: str,
    expected_province: str
) -> dict:

    raw_plate = prediction["plate"]
    raw_province = prediction["province"]

    start = perf_counter()

    normalized_plate = normalize_plate(
        raw_plate
    )

    province_result = correct_province(
        raw_province
    )

    processing_ms = (
        perf_counter() - start
    ) * 1000

    corrected_province = (
        province_result.province or ""
    )

    return {
        "raw_plate": raw_plate,
        "raw_province": raw_province,

        "normalized_plate": normalized_plate,
        "corrected_province": corrected_province,

        "province_status": province_result.status,
        "province_similarity": province_result.similarity,
        "province_reason": province_result.reason,
        "province_candidate": province_result.candidate,

        "plate_before": evaluate_text(
            raw_plate,
            expected_plate
        ),

        "plate_after": evaluate_text(
            normalized_plate,
            expected_plate
        ),

        "province_before": evaluate_text(
            raw_province,
            expected_province
        ),

        "province_after": evaluate_text(
            corrected_province,
            expected_province
        ),

        "ocr_latency_ms": prediction["latency_ms"],
        "postprocessing_ms": processing_ms
    }


def calculate_metrics(
    predictions: list,
    key: str
) -> dict:

    evaluations = [
        item[key]
        for item in predictions
    ]

    total = len(evaluations)

    exact_matches = sum(
        item["exact_match"]
        for item in evaluations
    )

    total_errors = sum(
        item["edit_distance"]
        for item in evaluations
    )

    total_characters = sum(
        len(item["ground_truth"])
        for item in evaluations
    )

    return {
        "total": total,
        "exact_matches": exact_matches,
        "exact_match_rate": (
            exact_matches / total
            if total else 0.0
        ),
        "cer": (
            total_errors / total_characters
            if total_characters else None
        )
    }


def calculate_transitions(
    predictions: list,
    before_key: str,
    after_key: str
) -> dict:

    improved = 0
    regressed = 0
    unchanged_correct = 0
    unchanged_incorrect = 0

    for item in predictions:

        before = item[before_key]["exact_match"]
        after = item[after_key]["exact_match"]

        if not before and after:
            improved += 1

        elif before and not after:
            regressed += 1

        elif before and after:
            unchanged_correct += 1

        else:
            unchanged_incorrect += 1

    return {
        "improved": improved,
        "regressed": regressed,
        "unchanged_correct": unchanged_correct,
        "unchanged_incorrect": unchanged_incorrect
    }


def summarize(predictions: list) -> dict:

    plate_before = calculate_metrics(
        predictions,
        "plate_before"
    )

    plate_after = calculate_metrics(
        predictions,
        "plate_after"
    )

    province_before = calculate_metrics(
        predictions,
        "province_before"
    )

    province_after = calculate_metrics(
        predictions,
        "province_after"
    )

    statuses = Counter(
        item["province_status"]
        for item in predictions
    )

    corrected = [
        item for item in predictions
        if item["province_status"] == "corrected"
    ]

    correct_corrections = sum(
        item["province_after"]["exact_match"]
        for item in corrected
    )

    joint_before = sum(
        item["plate_before"]["exact_match"]
        and item["province_before"]["exact_match"]
        for item in predictions
    )

    joint_after = sum(
        item["plate_after"]["exact_match"]
        and item["province_after"]["exact_match"]
        for item in predictions
    )

    total = len(predictions)

    return {
        "total_predictions": total,

        "plate_before": plate_before,
        "plate_after": plate_after,

        "province_before": province_before,
        "province_after": province_after,

        "plate_improvement_pp": (
            plate_after["exact_match_rate"]
            - plate_before["exact_match_rate"]
        ) * 100,

        "province_improvement_pp": (
            province_after["exact_match_rate"]
            - province_before["exact_match_rate"]
        ) * 100,

        "plate_transitions": calculate_transitions(
            predictions,
            "plate_before",
            "plate_after"
        ),

        "province_transitions": calculate_transitions(
            predictions,
            "province_before",
            "province_after"
        ),

        "province_statuses": dict(statuses),

        "correct_corrections": correct_corrections,

        "incorrect_corrections": (
            len(corrected) - correct_corrections
        ),

        "correction_accuracy": (
            correct_corrections / len(corrected)
            if corrected else None
        ),

        "joint_exact_before": joint_before / total,
        "joint_exact_after": joint_after / total,

        "average_ocr_ms": mean(
            item["ocr_latency_ms"]
            for item in predictions
        ),

        "average_postprocessing_ms": mean(
            item["postprocessing_ms"]
            for item in predictions
        )
    }


def evaluate_report(path: Path) -> list:

    report = json.loads(
        path.read_text(encoding="utf-8")
    )

    engine = report["engine"]
    device = report["device"]

    results = []

    for method_result in report["results"]:

        method = method_result["method"]

        print("=" * 75)
        print(f"Engine: {engine} ({device})")
        print(f"Method: {method}")
        print("=" * 75)

        records = []
        all_predictions = []

        for record in method_result["records"]:

            expected_plate = normalize_plate(
                record["ground_truth_plate"]
            )

            expected_province = normalize_province(
                record["ground_truth_province"]
            )

            predictions = [
                evaluate_prediction(
                    prediction,
                    expected_plate,
                    expected_province
                )
                for prediction in record["predictions"]
            ]

            all_predictions.extend(predictions)

            first = predictions[0]

            print("-" * 75)
            print(f"Image: {record['id']}")
            print(f"Expected plate: {expected_plate}")
            print(f"Raw plate: {first['raw_plate']}")
            print(
                f"Normalized plate: "
                f"{first['normalized_plate']}"
            )

            print(
                f"Expected province: "
                f"{expected_province}"
            )

            print(
                f"Raw province: "
                f"{first['raw_province']}"
            )

            print(
                f"Corrected province: "
                f"{first['corrected_province'] or 'UNKNOWN'}"
            )

            print(
                f"Province status: "
                f"{first['province_status']}"
            )

            print(
                f"Province similarity: "
                f"{first['province_similarity']:.2%}"
            )

            plate_pass = first["plate_after"]["exact_match"]
            province_pass = first["province_after"]["exact_match"]

            print(
                f"Plate: "
                f"{'PASS' if plate_pass else 'MISMATCH'}"
            )

            print(
                f"Province: "
                f"{'PASS' if province_pass else 'MISMATCH'}"
            )

            records.append({
                "id": record["id"],
                "condition": record["condition"],
                "ground_truth_plate": expected_plate,
                "ground_truth_province": expected_province,
                "predictions": predictions
            })

        summary = summarize(all_predictions)

        print("-" * 75)

        print(
            f"Plate exact match: "
            f"{summary['plate_before']['exact_match_rate']:.2%}"
            f" -> "
            f"{summary['plate_after']['exact_match_rate']:.2%}"
        )

        print(
            f"Province exact match: "
            f"{summary['province_before']['exact_match_rate']:.2%}"
            f" -> "
            f"{summary['province_after']['exact_match_rate']:.2%}"
        )

        print(
            f"Joint exact match: "
            f"{summary['joint_exact_before']:.2%}"
            f" -> "
            f"{summary['joint_exact_after']:.2%}"
        )

        print(
            f"Incorrect province corrections: "
            f"{summary['incorrect_corrections']}"
        )

        print(
            f"Postprocessing latency: "
            f"{summary['average_postprocessing_ms']:.4f} ms"
        )

        results.append({
            "engine": engine,
            "device": device,
            "method": method,
            "dataset_size": len(records),
            "summary": summary,
            "records": records
        })

    return results


def main():

    all_results = []

    print("=" * 90)
    print("Vision - Normalized OCR Evaluation")
    print("=" * 90)

    for path in INPUT_REPORTS:

        if not path.exists():
            raise FileNotFoundError(path)

        all_results.extend(
            evaluate_report(path)
        )

    print("=" * 90)
    print("Normalized OCR Evaluation Summary")
    print("=" * 90)

    print(
        f"{'Engine':<12}"
        f"{'Method':<12}"
        f"{'Plate Before':>14}"
        f"{'Plate After':>14}"
        f"{'Prov Before':>14}"
        f"{'Prov After':>14}"
    )

    for result in all_results:

        summary = result["summary"]

        print(
            f"{result['engine']:<12}"
            f"{result['method']:<12}"
            f"{summary['plate_before']['exact_match_rate']:>14.2%}"
            f"{summary['plate_after']['exact_match_rate']:>14.2%}"
            f"{summary['province_before']['exact_match_rate']:>14.2%}"
            f"{summary['province_after']['exact_match_rate']:>14.2%}"
        )

    print("=" * 90)
    print("Additional Metrics")
    print("=" * 90)

    for result in all_results:

        summary = result["summary"]

        print("-" * 90)

        print(
            f"{result['engine']} - "
            f"{result['method']}"
        )

        print(
            f"Plate CER: "
            f"{summary['plate_before']['cer']:.2%}"
            f" -> "
            f"{summary['plate_after']['cer']:.2%}"
        )

        print(
            f"Province CER: "
            f"{summary['province_before']['cer']:.2%}"
            f" -> "
            f"{summary['province_after']['cer']:.2%}"
        )

        print(
            f"Joint exact match: "
            f"{summary['joint_exact_after']:.2%}"
        )

        print(
            f"Province statuses: "
            f"{summary['province_statuses']}"
        )

        print(
            f"Correct corrections: "
            f"{summary['correct_corrections']}"
        )

        print(
            f"Incorrect corrections: "
            f"{summary['incorrect_corrections']}"
        )

        print(
            f"Plate transitions: "
            f"{summary['plate_transitions']}"
        )

        print(
            f"Province transitions: "
            f"{summary['province_transitions']}"
        )

        print(
            f"Postprocessing: "
            f"{summary['average_postprocessing_ms']:.4f} ms"
        )

    output = {
        "experiment": "normalized_ocr_evaluation",
        "total_configurations": len(all_results),
        "total_predictions": sum(
            item["summary"]["total_predictions"]
            for item in all_results
        ),
        "results": all_results
    }

    OUTPUT_PATH.write_text(
        json.dumps(
            output,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )

    print("=" * 90)
    print(f"Saved: {OUTPUT_PATH}")
    print("Normalized OCR Evaluation completed!")
    print("=" * 90)


if __name__ == "__main__":
    main()
