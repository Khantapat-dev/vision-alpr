
from pathlib import Path
from time import perf_counter
import json
import shutil

import cv2
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parents[2]

DATASET_DIR = BASE_DIR / "datasets" / "ocr_evaluation"

IMAGE_DIR = DATASET_DIR / "images"
CROP_DIR = DATASET_DIR / "crops"
PREVIEW_DIR = DATASET_DIR / "previews"

ANNOTATION_PATH = DATASET_DIR / "annotations.json"
REPORT_PATH = DATASET_DIR / "cropping_report.json"

MODEL_PATH = (
    BASE_DIR / "weights"
    / "license-plate-finetune-v1n.pt"
)

DEVICE = "mps"
CONFIDENCE_THRESHOLD = 0.65
PADDING_RATIO = 0.05

# Images that have already been cropped manually
ALREADY_CROPPED = {
    "plate_001"
}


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


def crop_plate(image, coordinates):

    height, width = image.shape[:2]

    x1, y1, x2, y2 = coordinates

    box_width = x2 - x1
    box_height = y2 - y1

    padding_x = int(
        box_width * PADDING_RATIO
    )

    padding_y = int(
        box_height * PADDING_RATIO
    )

    x1 = max(0, x1 - padding_x)
    y1 = max(0, y1 - padding_y)

    x2 = min(width, x2 + padding_x)
    y2 = min(height, y2 + padding_y)

    return image[y1:y2, x1:x2]


def main():

    CROP_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    PREVIEW_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    annotations = json.loads(
        ANNOTATION_PATH.read_text(
            encoding="utf-8"
        )
    )

    print("=" * 70)
    print("Vision - Dataset Cropping")
    print("=" * 70)

    print(f"Device: {DEVICE}")
    print(f"Annotations: {len(annotations)}")

    model = YOLO(str(MODEL_PATH))

    records = []

    for index, item in enumerate(
        annotations,
        start=1
    ):

        image_id = item["id"]
        image_path = IMAGE_DIR / item["filename"]

        crop_path = CROP_DIR / f"{image_id}.png"

        image = cv2.imread(str(image_path))

        print("-" * 70)
        print(
            f"Image [{index}/{len(annotations)}]: "
            f"{item['filename']}"
        )

        if image is None:

            records.append({
                **item,
                "status": "failed",
                "reason": "cannot_read_image"
            })

            print("[FAILED] Cannot read image")
            continue

        height, width = image.shape[:2]

        print(f"Original size: {width}x{height}")

        confidence = None
        inference_ms = None

        if image_id in ALREADY_CROPPED:

            crop = image.copy()
            source = "existing_crop"

            print("Using existing cropped image")

        else:

            start = perf_counter()

            result = model.predict(
                source=image,
                conf=CONFIDENCE_THRESHOLD,
                imgsz=640,
                device=DEVICE,
                verbose=False
            )[0]

            inference_ms = (
                perf_counter() - start
            ) * 1000

            boxes = result.boxes

            if boxes is None or len(boxes) == 0:

                records.append({
                    **item,
                    "status": "failed",
                    "reason": "plate_not_detected"
                })

                print("[FAILED] Plate not detected")
                continue

            # Select the highest-confidence detection
            best_index = int(
                boxes.conf.argmax().item()
            )

            best_box = boxes[best_index]

            confidence = float(
                best_box.conf.item()
            )

            coordinates = [
                int(value)
                for value in
                best_box.xyxy[0].cpu().tolist()
            ]

            crop = crop_plate(
                image,
                coordinates
            )

            source = "yolo_detection"

            preview = image.copy()

            x1, y1, x2, y2 = coordinates

            cv2.rectangle(
                preview,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.imwrite(
                str(
                    PREVIEW_DIR
                    / f"{image_id}.jpg"
                ),
                preview
            )

            print(
                f"Detection confidence: "
                f"{confidence:.2%}"
            )

            print(
                f"Inference time: "
                f"{inference_ms:.2f} ms"
            )

        if crop.size == 0:

            records.append({
                **item,
                "status": "failed",
                "reason": "empty_crop"
            })

            print("[FAILED] Empty crop")
            continue

        crop_height, crop_width = crop.shape[:2]

        sharpness = calculate_sharpness(crop)

        saved = cv2.imwrite(
            str(crop_path),
            crop
        )

        if not saved:

            records.append({
                **item,
                "status": "failed",
                "reason": "cannot_save_crop"
            })

            print("[FAILED] Cannot save crop")
            continue

        records.append({
            **item,
            "status": "success",
            "source": source,
            "crop_filename": crop_path.name,
            "original_width": width,
            "original_height": height,
            "crop_width": crop_width,
            "crop_height": crop_height,
            "aspect_ratio": round(
                crop_width / crop_height, 2
            ),
            "sharpness": round(sharpness, 2),
            "detection_confidence": confidence,
            "inference_ms": inference_ms
        })

        print(
            f"Cropped size: "
            f"{crop_width}x{crop_height}"
        )

        print(f"Sharpness: {sharpness:.2f}")
        print(f"Saved: {crop_path.name}")
        print("[SUCCESS]")

    successful = [
        item for item in records
        if item["status"] == "success"
    ]

    failed = [
        item for item in records
        if item["status"] == "failed"
    ]

    report = {
        "device": DEVICE,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "total": len(annotations),
        "successful": len(successful),
        "failed": len(failed),
        "records": records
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
    print("Dataset Cropping Summary")
    print("=" * 70)

    print(f"Total: {len(annotations)}")
    print(f"Successful: {len(successful)}")
    print(f"Failed: {len(failed)}")

    for item in failed:

        print(
            f"- {item['filename']}: "
            f"{item['reason']}"
        )

    print(f"Saved report: {REPORT_PATH}")
    print("=" * 70)


if __name__ == "__main__":
    main()
