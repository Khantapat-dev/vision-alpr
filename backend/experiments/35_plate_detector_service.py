
from pathlib import Path
from time import perf_counter

import cv2

from app.services.plate_detector import (
    LicensePlateDetector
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
    / "detector_service"
)


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 70)
    print("Vision - License Plate Detector Service")
    print("=" * 70)

    image = cv2.imread(str(IMAGE_PATH))

    if image is None:
        raise FileNotFoundError(IMAGE_PATH)

    start = perf_counter()

    detector = LicensePlateDetector(
        model_path=MODEL_PATH
    )

    initialization_ms = (
        perf_counter() - start
    ) * 1000

    print(f"Model: {MODEL_PATH.name}")
    print(f"Device: {detector.device}")
    print(f"Image: {IMAGE_PATH.name}")

    print(
        f"Initialization: "
        f"{initialization_ms:.2f} ms"
    )

    result = detector.detect(image)

    preview = image.copy()

    print("=" * 70)
    print(f"Detected plates: {result.total}")

    print(
        f"Inference: "
        f"{result.inference_ms:.2f} ms"
    )

    print(
        f"Total processing: "
        f"{result.processing_ms:.2f} ms"
    )

    for index, detection in enumerate(
        result.detections,
        start=1
    ):

        bbox = detection.bbox
        padded = detection.padded_bbox

        print("-" * 70)
        print(f"Plate #{index}")

        print(
            f"Confidence: "
            f"{detection.confidence:.2%}"
        )

        print(f"Bounding box: {bbox}")

        print(
            f"Crop size: "
            f"{detection.width}x{detection.height}"
        )

        print(
            f"Aspect ratio: "
            f"{bbox.aspect_ratio:.2f}"
        )

        print(
            f"Sharpness: "
            f"{detection.sharpness:.2f}"
        )

        crop_path = (
            OUTPUT_DIR
            / f"plate_{index:03d}.png"
        )

        cv2.imwrite(
            str(crop_path),
            detection.crop
        )

        cv2.rectangle(
            preview,
            (padded.x1, padded.y1),
            (padded.x2, padded.y2),
            (255, 150, 0),
            2
        )

        cv2.rectangle(
            preview,
            (bbox.x1, bbox.y1),
            (bbox.x2, bbox.y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            preview,
            f"Plate {detection.confidence:.2%}",
            (bbox.x1, max(20, bbox.y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        print(f"Saved: {crop_path.name}")

    preview_path = OUTPUT_DIR / "preview.jpg"

    cv2.imwrite(
        str(preview_path),
        preview
    )

    print("=" * 70)
    print(f"Preview: {preview_path}")
    print("Detector Service completed!")
    print("=" * 70)


if __name__ == "__main__":
    main()
