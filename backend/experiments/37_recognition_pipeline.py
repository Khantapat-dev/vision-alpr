
from pathlib import Path
from time import perf_counter
from dataclasses import asdict

import json
import cv2

from app.services.plate_detector import (
    LicensePlateDetector
)

from app.services.paddle_ocr import (
    PaddleOCRService
)

from app.pipelines.recognition_pipeline import (
    RecognitionPipeline
)


BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    BASE_DIR
    / "weights"
    / "license-plate-finetune-v1n.pt"
)

IMAGE_PATH = (
    BASE_DIR
    / "datasets"
    / "ocr_evaluation"
    / "images"
    / "plate_002.jpeg"
)

OUTPUT_DIR = (
    BASE_DIR
    / "samples"
    / "output"
    / "recognition_pipeline"
)


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 75)
    print("Vision - End-to-End Recognition Pipeline")
    print("=" * 75)

    image = cv2.imread(str(IMAGE_PATH))

    if image is None:
        raise FileNotFoundError(IMAGE_PATH)

    # Initialize services

    start = perf_counter()

    detector = LicensePlateDetector(
        model_path=MODEL_PATH
    )

    ocr = PaddleOCRService(
        device="cpu"
    )

    pipeline = RecognitionPipeline(
        detector=detector,
        ocr=ocr
    )

    initialization_ms = (
        perf_counter() - start
    ) * 1000

    print(f"Image: {IMAGE_PATH.name}")
    print(f"Detection device: {detector.device}")
    print(f"OCR device: {ocr.device}")

    print(
        f"Initialization: "
        f"{initialization_ms:.2f} ms"
    )

    # Execute complete pipeline

    result = pipeline.process(image)

    preview = image.copy()

    records = []

    for index, item in enumerate(
        result.plates,
        start=1
    ):

        detection = item.detection
        ocr_result = item.ocr
        recognition = item.recognition

        print("-" * 75)
        print(f"Plate #{index}")
        print("-" * 75)

        print(
            f"Detection confidence: "
            f"{detection.confidence:.2%}"
        )

        print(
            f"Crop size: "
            f"{detection.width}x{detection.height}"
        )

        print(
            f"Sharpness: "
            f"{detection.sharpness:.2f}"
        )

        print(f"Raw plate: {recognition.raw_plate}")
        print(f"Raw province: {recognition.raw_province}")

        print(f"Normalized plate: {recognition.plate}")
        print(f"Corrected province: {recognition.province}")

        print(
            f"Plate confidence: "
            f"{recognition.plate_confidence:.2%}"
        )

        print(
            f"Province confidence: "
            f"{recognition.province_confidence:.2%}"
        )

        print(
            f"Province similarity: "
            f"{recognition.province_similarity:.2%}"
        )

        print(
            f"Province status: "
            f"{recognition.province_status}"
        )

        print(f"Plate valid: {recognition.plate_valid}")
        print(f"Status: {recognition.status.value}")
        print(f"Reason: {recognition.reason}")
        print(f"Plate key: {recognition.plate_key}")

        print(
            f"Plate processing: "
            f"{item.processing_ms:.2f} ms"
        )

        # Save plate crop

        crop_path = (
            OUTPUT_DIR
            / f"plate_{index:03d}.png"
        )

        if not cv2.imwrite(
            str(crop_path),
            detection.crop
        ):
            raise IOError(
                f"Failed to save {crop_path}"
            )

        # Draw bounding box

        colors = {
            "accepted": (0, 255, 0),
            "retry": (0, 165, 255),
            "rejected": (0, 0, 255)
        }

        color = colors[
            recognition.status.value
        ]

        bbox = detection.bbox

        cv2.rectangle(
            preview,
            (bbox.x1, bbox.y1),
            (bbox.x2, bbox.y2),
            color,
            2
        )

        cv2.putText(
            preview,
            recognition.status.value.upper(),
            (bbox.x1, max(20, bbox.y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

        # Prepare serializable output

        records.append({
            "index": index,

            "detection": {
                "bbox": asdict(detection.bbox),
                "padded_bbox": asdict(
                    detection.padded_bbox
                ),
                "confidence": detection.confidence,
                "sharpness": detection.sharpness,
                "crop_width": detection.width,
                "crop_height": detection.height,
                "crop_filename": crop_path.name
            },

            "ocr": asdict(ocr_result),

            "recognition": {
                **asdict(recognition),
                "status": recognition.status.value,
                "plate_key": recognition.plate_key
            },

            "processing_ms": item.processing_ms
        })

    # Print pipeline summary

    print("=" * 75)
    print("Recognition Pipeline Summary")
    print("=" * 75)

    print(f"Detected plates: {result.total}")
    print(f"Accepted: {len(result.accepted)}")
    print(f"Retry: {len(result.retry)}")
    print(f"Rejected: {len(result.rejected)}")

    print("-" * 75)

    print(f"Detection: {result.detection_ms:.2f} ms")
    print(f"OCR: {result.ocr_ms:.2f} ms")

    print(
        f"Validation: "
        f"{result.validation_ms:.4f} ms"
    )

    print(f"Total: {result.total_ms:.2f} ms")

    # Save output

    preview_path = OUTPUT_DIR / "preview.jpg"

    if not cv2.imwrite(
        str(preview_path),
        preview
    ):
        raise IOError(
            f"Failed to save {preview_path}"
        )

    output = {
        "image": IMAGE_PATH.name,
        "detection_device": detector.device,
        "ocr_device": ocr.device,
        "initialization_ms": initialization_ms,

        "summary": {
            "total": result.total,
            "accepted": len(result.accepted),
            "retry": len(result.retry),
            "rejected": len(result.rejected)
        },

        "timing": {
            "detection_ms": result.detection_ms,
            "ocr_ms": result.ocr_ms,
            "validation_ms": result.validation_ms,
            "total_ms": result.total_ms
        },

        "plates": records
    }

    output_path = OUTPUT_DIR / "result.json"

    output_path.write_text(
        json.dumps(
            output,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )

    print("=" * 75)
    print(f"Preview: {preview_path}")
    print(f"Result: {output_path}")
    print("Recognition Pipeline completed!")
    print("=" * 75)


if __name__ == "__main__":
    main()
