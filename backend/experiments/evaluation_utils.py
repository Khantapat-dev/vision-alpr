from statistics import mean
import unicodedata

import cv2
import numpy as np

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
