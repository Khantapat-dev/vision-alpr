
from pathlib import Path
from collections import Counter
import json
import re

import cv2

BASE_DIR = Path(__file__).resolve().parents[2]

DATASET_DIR = (
    BASE_DIR / "datasets" / "ocr_evaluation"
)

IMAGE_DIR = DATASET_DIR / "images"
ANNOTATION_PATH = DATASET_DIR / "annotations.json"
REPORT_PATH = DATASET_DIR / "validation_report.json"

REQUIRED_FIELDS = {
    "id",
    "filename",
    "plate",
    "province",
    "condition"
}

VALID_CONDITIONS = {
    "clear",
    "angled",
    "blurred",
    "low_light",
    "low_resolution"
}

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp"
}

# Preliminary format for standard private cars
PLATE_PATTERN = re.compile(
    r"[0-9]?[ก-ฮ]{2}[0-9]{1,4}"
)


def calculate_sharpness(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    return float(
        cv2.Laplacian(
            gray,
            cv2.CV_64F
        ).var()
    )


def main():

    annotations = json.loads(
        ANNOTATION_PATH.read_text(
            encoding="utf-8"
        )
    )

    if not isinstance(annotations, list):
        raise ValueError(
            "Annotations must be a JSON array."
        )

    image_files = {
        path.name
        for path in IMAGE_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    }

    errors = []
    warnings = []
    valid_records = []

    seen_ids = set()
    seen_filenames = set()

    condition_counts = Counter()
    province_counts = Counter()

    print("=" * 70)
    print("Vision - Dataset Validation")
    print("=" * 70)

    for index, item in enumerate(annotations):

        record_errors = []

        if not isinstance(item, dict):
            errors.append(
                f"Record {index}: Invalid object"
            )
            continue

        missing_fields = (
            REQUIRED_FIELDS - item.keys()
        )

        if missing_fields:

            errors.append(
                f"Record {index}: "
                f"Missing fields {missing_fields}"
            )

            continue

        invalid_fields = [
            field
            for field in REQUIRED_FIELDS
            if not isinstance(item[field], str)
            or not item[field].strip()
        ]

        if invalid_fields:
            errors.append(
                f"Record {index}: "
                f"Invalid fields {invalid_fields}"
            )
            continue

        image_id = item["id"]
        filename = item["filename"]
        plate = item["plate"]
        province = item["province"]
        condition = item["condition"]

        print("-" * 70)
        print(f"Image: {filename}")
        print(f"Plate: {plate}")
        print(f"Province: {province}")
        print(f"Condition: {condition}")

        if image_id in seen_ids:
            record_errors.append("Duplicate ID")

        if filename in seen_filenames:
            record_errors.append("Duplicate filename")

        seen_ids.add(image_id)
        seen_filenames.add(filename)

        if filename not in image_files:
            record_errors.append("Image not found")

        if condition not in VALID_CONDITIONS:
            record_errors.append(
                "Invalid image condition"
            )

        if not PLATE_PATTERN.fullmatch(plate):
            record_errors.append(
                "Unsupported plate format"
            )

        if record_errors:

            for error in record_errors:
                errors.append(f"{filename}: {error}")
                print(f"[ERROR] {error}")

            continue

        image_path = IMAGE_DIR / filename

        image = cv2.imread(str(image_path))

        if image is None:

            errors.append(
                f"{filename}: Cannot read image"
            )

            print("[ERROR] Cannot read image")
            continue

        height, width = image.shape[:2]

        aspect_ratio = width / height

        sharpness = calculate_sharpness(image)

        if width < 40 or height < 15:

            warnings.append(
                f"{filename}: Small image size"
            )

        record = {
            **item,
            "width": width,
            "height": height,
            "aspect_ratio": round(
                aspect_ratio, 2
            ),
            "sharpness": round(
                sharpness, 2
            )
        }

        valid_records.append(record)

        condition_counts[condition] += 1
        province_counts[province] += 1

        print(f"Resolution: {width}x{height}")
        print(f"Aspect ratio: {aspect_ratio:.2f}")
        print(f"Sharpness: {sharpness:.2f}")
        print("[PASS] Validation passed")

    unannotated_images = sorted(
        image_files - seen_filenames
    )

    for filename in unannotated_images:

        warnings.append(
            f"{filename}: Missing annotation"
        )

    print("=" * 70)
    print("Dataset Summary")
    print("=" * 70)

    print(f"Total images: {len(image_files)}")
    print(f"Annotations: {len(annotations)}")
    print(f"Valid records: {len(valid_records)}")
    print(
        f"Unannotated: {len(unannotated_images)}"
    )
    print(f"Errors: {len(errors)}")
    print(f"Warnings: {len(warnings)}")

    print("-" * 70)
    print("Condition Distribution")

    for condition in sorted(VALID_CONDITIONS):

        print(
            f"{condition}: "
            f"{condition_counts[condition]}"
        )

    print("-" * 70)
    print("Province Distribution")

    for province, count in province_counts.items():
        print(f"{province}: {count}")

    print("-" * 70)
    print("Errors")

    for error in errors:
        print(f"- {error}")

    print("-" * 70)
    print("Warnings")

    for warning in warnings:
        print(f"- {warning}")

    is_valid = (
        len(errors) == 0
        and len(valid_records) > 0
    )

    report = {
        "is_valid": is_valid,
        "total_images": len(image_files),
        "total_annotations": len(annotations),
        "valid_records": len(valid_records),
        "unannotated_images": unannotated_images,
        "condition_distribution": dict(
            condition_counts
        ),
        "province_distribution": dict(
            province_counts
        ),
        "errors": errors,
        "warnings": warnings,
        "records": valid_records
    }

    REPORT_PATH.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )

    print("=" * 70)

    if is_valid:
        print("Dataset is ready for evaluation!")
    else:
        print("Dataset validation failed!")

    print(f"Saved: {REPORT_PATH}")
    print("=" * 70)


if __name__ == "__main__":
    main()
