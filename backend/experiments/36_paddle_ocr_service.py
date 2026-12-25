
from pathlib import Path
from time import perf_counter
from dataclasses import asdict

import json
import cv2
import numpy as np

from app.services.paddle_ocr import (
    PaddleOCRService
)


BASE_DIR = Path(__file__).resolve().parents[2]

IMAGE_PATH = (
    BASE_DIR
    / "samples"
    / "output"
    / "detector_service"
    / "plate_001.png"
)

OUTPUT_DIR = (
    BASE_DIR
    / "samples"
    / "output"
    / "ocr_service"
)


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 70)
    print("Vision - PaddleOCR Service")
    print("=" * 70)

    image = cv2.imread(str(IMAGE_PATH))

    if image is None:
        raise FileNotFoundError(IMAGE_PATH)

    start = perf_counter()

    ocr = PaddleOCRService()

    initialization_ms = (
        perf_counter() - start
    ) * 1000

    print(f"Engine: PaddleOCR")
    print(f"Model: PP-OCRv5")
    print(f"Device: {ocr.device}")
    print(f"Image: {IMAGE_PATH.name}")

    print(
        f"Image size: "
        f"{image.shape[1]}x{image.shape[0]}"
    )

    print(
        f"Initialization: "
        f"{initialization_ms:.2f} ms"
    )

    result = ocr.recognize(image)

    print("=" * 70)
    print("OCR Text Regions")
    print("=" * 70)

    preview = image.copy()

    groups = [
        (
            "PLATE",
            result.plate_regions,
            (255, 100, 0)
        ),
        (
            "PROVINCE",
            result.province_regions,
            (0, 255, 0)
        ),
        (
            "IGNORED",
            result.ignored_regions,
            (0, 165, 255)
        )
    ]

    for label, regions, color in groups:

        for region in regions:

            print("-" * 70)
            print(f"Type: {label}")
            print(f"Text: {region.text}")

            print(
                f"Confidence: "
                f"{region.confidence:.2%}"
            )

            print(
                f"Relative Y: "
                f"{region.relative_y:.2%}"
            )

            points = np.asarray(
                region.polygon,
                dtype=np.int32
            ).reshape((-1, 1, 2))

            cv2.polylines(
                preview,
                [points],
                True,
                color,
                2
            )

    height, width = preview.shape[:2]

    for boundary in [
        ocr.plate_region_end,
        ocr.province_region_end
    ]:

        y = min(
            height - 1,
            round(height * boundary)
        )

        cv2.line(
            preview,
            (0, y),
            (width - 1, y),
            (0, 0, 255),
            1
        )

    print("=" * 70)
    print("OCR Result")
    print("=" * 70)

    print(f"Plate: {result.plate}")

    print(
        f"Plate confidence: "
        f"{result.plate_confidence:.2%}"
    )

    print(f"Province: {result.province}")

    print(
        f"Province confidence: "
        f"{result.province_confidence:.2%}"
    )

    print(f"Total regions: {result.total_regions}")

    print(
        f"Plate regions: "
        f"{len(result.plate_regions)}"
    )

    print(
        f"Province regions: "
        f"{len(result.province_regions)}"
    )

    print(
        f"Ignored regions: "
        f"{len(result.ignored_regions)}"
    )

    print(
        f"Inference: "
        f"{result.inference_ms:.2f} ms"
    )

    print(
        f"Total processing: "
        f"{result.processing_ms:.2f} ms"
    )

    preview_path = OUTPUT_DIR / "preview.jpg"

    if not cv2.imwrite(
        str(preview_path),
        preview
    ):
        raise IOError(
            f"Failed to save {preview_path}"
        )

    output_path = OUTPUT_DIR / "result.json"

    output = {
        "engine": "PaddleOCR",
        "device": ocr.device,
        "image": IMAGE_PATH.name,
        "initialization_ms": initialization_ms,
        **asdict(result)
    }

    output_path.write_text(
        json.dumps(
            output,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )

    print("=" * 70)
    print(f"Preview: {preview_path}")
    print(f"Result: {output_path}")
    print("PaddleOCR Service completed!")
    print("=" * 70)


if __name__ == "__main__":
    main()
