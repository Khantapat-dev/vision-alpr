
import argparse
import json

from pathlib import Path
from datetime import datetime
from dataclasses import asdict
from time import perf_counter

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

DEFAULT_MODEL = (
    BASE_DIR
    / "weights"
    / "license-plate-finetune-v1n.pt"
)

DEFAULT_OUTPUT = (
    BASE_DIR
    / "samples"
    / "output"
    / "image_recognition"
)


STATUS_COLORS = {
    "accepted": (0, 255, 0),
    "retry": (0, 165, 255),
    "rejected": (0, 0, 255)
}


def parse_arguments():

    parser = argparse.ArgumentParser(
        description="Vision - Thai License Plate Recognition"
    )

    parser.add_argument(
        "image",
        type=Path,
        help="Path to input image"
    )

    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "mps"],
        default=None
    )

    parser.add_argument(
        "--confidence",
        type=float,
        default=0.65
    )

    parser.add_argument(
        "--padding",
        type=float,
        default=0.05
    )

    args = parser.parse_args()

    if not 0 < args.confidence <= 1:
        parser.error(
            "Confidence must be greater than 0 and at most 1"
        )

    if not 0 <= args.padding <= 0.5:
        parser.error(
            "Padding must be between 0 and 0.5"
        )

    return args


def save_image(
    path: Path,
    image
):

    if not cv2.imwrite(str(path), image):

        raise IOError(
            f"Failed to save image: {path}"
        )


def main():

    args = parse_arguments()

    image_path = args.image.expanduser().resolve()

    if not image_path.is_file():

        raise FileNotFoundError(image_path)

    image = cv2.imread(str(image_path))

    if image is None:

        raise ValueError(
            f"Unable to read image: {image_path}"
        )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_dir = (
        args.output
        / f"{image_path.stem}_{timestamp}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 75)
    print("Vision - Image Recognition Demo")
    print("=" * 75)

    print(f"Image: {image_path.name}")

    print(
        f"Resolution: "
        f"{image.shape[1]}x{image.shape[0]}"
    )

    start = perf_counter()

    detector = LicensePlateDetector(
        model_path=args.model,
        device=args.device,
        confidence=args.confidence,
        padding=args.padding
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

    print(f"Detection device: {detector.device}")
    print(f"OCR device: {ocr.device}")

    print(
        f"Initialization: "
        f"{initialization_ms:.2f} ms"
    )

    result = pipeline.process(image)

    preview = image.copy()

    records = []

    for index, item in enumerate(
        result.plates,
        start=1
    ):

        detection = item.detection
        recognition = item.recognition

        status = recognition.status.value

        print("-" * 75)
        print(f"Plate #{index}")
        print("-" * 75)

        print(f"Plate: {recognition.plate or 'UNKNOWN'}")

        print(
            f"Province: "
            f"{recognition.province or 'UNKNOWN'}"
        )

        print(f"Status: {status.upper()}")
        print(f"Reason: {recognition.reason}")

        print(
            f"Detection confidence: "
            f"{detection.confidence:.2%}"
        )

        print(
            f"Plate confidence: "
            f"{recognition.plate_confidence:.2%}"
        )

        print(
            f"Province confidence: "
            f"{recognition.province_confidence:.2%}"
        )

        print(f"Plate key: {recognition.plate_key}")

        crop_path = (
            output_dir
            / f"plate_{index:03d}.png"
        )

        save_image(
            crop_path,
            detection.crop
        )

        bbox = detection.bbox

        color = STATUS_COLORS[status]

        cv2.rectangle(
            preview,
            (bbox.x1, bbox.y1),
            (bbox.x2, bbox.y2),
            color,
            2
        )

        label = (
            f"#{index} {status.upper()}"
        )

        cv2.putText(
            preview,
            label,
            (bbox.x1, max(20, bbox.y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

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

            "ocr": asdict(item.ocr),

            "recognition": {
                **asdict(recognition),
                "status": status,
                "plate_key": recognition.plate_key
            },

            "processing_ms": item.processing_ms
        })

    preview_path = output_dir / "preview.jpg"

    save_image(
        preview_path,
        preview
    )

    report = {
        "image": image_path.name,

        "configuration": {
            "model": str(args.model),
            "detection_device": detector.device,
            "ocr_device": ocr.device,
            "confidence": args.confidence,
            "padding": args.padding
        },

        "summary": {
            "total": result.total,
            "accepted": len(result.accepted),
            "retry": len(result.retry),
            "rejected": len(result.rejected)
        },

        "timing": {
            "initialization_ms": initialization_ms,
            "detection_ms": result.detection_ms,
            "ocr_ms": result.ocr_ms,
            "validation_ms": result.validation_ms,
            "total_ms": result.total_ms
        },

        "plates": records
    }

    report_path = output_dir / "result.json"

    report_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )

    print("=" * 75)
    print("Recognition Summary")
    print("=" * 75)

    print(f"Detected: {result.total}")
    print(f"Accepted: {len(result.accepted)}")
    print(f"Retry: {len(result.retry)}")
    print(f"Rejected: {len(result.rejected)}")

    print("-" * 75)

    print(
        f"Detection: "
        f"{result.detection_ms:.2f} ms"
    )

    print(
        f"OCR: "
        f"{result.ocr_ms:.2f} ms"
    )

    print(
        f"Validation: "
        f"{result.validation_ms:.4f} ms"
    )

    print(
        f"Total: "
        f"{result.total_ms:.2f} ms"
    )

    print("=" * 75)
    print(f"Output directory: {output_dir}")
    print(f"Preview: {preview_path}")
    print(f"Report: {report_path}")
    print("Image recognition completed!")
    print("=" * 75)


if __name__ == "__main__":
    main()
