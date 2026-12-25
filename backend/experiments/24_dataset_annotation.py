
from pathlib import Path
import json
import unicodedata

import cv2

BASE_DIR = Path(__file__).resolve().parents[2]

DATASET_DIR = BASE_DIR / "datasets" / "ocr_evaluation"
IMAGE_DIR = DATASET_DIR / "images"
ANNOTATION_PATH = DATASET_DIR / "annotations.json"

CONDITIONS = {
    "1": "clear",
    "2": "angled",
    "3": "blurred",
    "4": "low_light",
    "5": "low_resolution"
}

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp"
}


def normalize_text(text):
    text = unicodedata.normalize("NFC", text)
    return "".join(text.split())


def load_annotations():

    if not ANNOTATION_PATH.exists():
        return []

    content = ANNOTATION_PATH.read_text(
        encoding="utf-8"
    ).strip()

    if not content:
        return []

    return json.loads(content)


def save_annotations(annotations):

    ANNOTATION_PATH.write_text(
        json.dumps(
            annotations,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )


def show_image(image):

    height, width = image.shape[:2]

    scale = min(
        800 / width,
        500 / height
    )

    preview = cv2.resize(
        image,
        (
            max(1, int(width * scale)),
            max(1, int(height * scale))
        ),
        interpolation=(
            cv2.INTER_CUBIC
            if scale > 1
            else cv2.INTER_AREA
        )
    )

    cv2.imshow("Vision - Annotation", preview)
    cv2.waitKey(1)


def main():

    IMAGE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    annotations = load_annotations()

    annotated_files = {
        item["filename"]
        for item in annotations
    }

    images = sorted(
        path
        for path in IMAGE_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    print("=" * 60)
    print("Vision - Dataset Annotation")
    print("=" * 60)

    print(f"Total images: {len(images)}")
    print(f"Already annotated: {len(annotated_files)}")

    try:

        for index, image_path in enumerate(
            images,
            start=1
        ):

            if image_path.name in annotated_files:
                continue

            image = cv2.imread(str(image_path))

            if image is None:
                print(f"Cannot read: {image_path.name}")
                continue

            print("=" * 60)
            print(
                f"Image [{index}/{len(images)}]: "
                f"{image_path.name}"
            )

            show_image(image)

            print("Press any key in image window.")
            cv2.waitKey(0)

            plate = input(
                "Plate (q=quit, s=skip): "
            ).strip()

            if plate.lower() == "q":
                break

            if plate.lower() == "s":
                continue

            if not plate:
                print("Empty plate. Skipped.")
                continue

            province = input(
                "Province: "
            ).strip()

            if not province:
                print("Empty province. Skipped.")
                continue

            print("\nImage conditions:")

            for key, value in CONDITIONS.items():
                print(f"{key}. {value}")

            while True:

                choice = input(
                    "Select condition: "
                ).strip()

                if choice in CONDITIONS:
                    break

                print("Invalid condition.")

            annotation = {
                "id": image_path.stem,
                "filename": image_path.name,
                "plate": normalize_text(plate),
                "province": normalize_text(province),
                "condition": CONDITIONS[choice]
            }

            print(
                json.dumps(
                    annotation,
                    ensure_ascii=False,
                    indent=4
                )
            )

            confirm = input(
                "Save annotation? (y/n): "
            ).strip().lower()

            if confirm != "y":
                print("Skipped.")
                continue

            annotations.append(annotation)

            save_annotations(annotations)

            annotated_files.add(image_path.name)

            print("Annotation saved successfully!")

    except KeyboardInterrupt:

        print("\nAnnotation interrupted.")

    finally:

        cv2.destroyAllWindows()

        print("=" * 60)
        print(f"Total images: {len(images)}")
        print(f"Annotated: {len(annotations)}")
        print(f"Saved: {ANNOTATION_PATH}")
        print("=" * 60)


if __name__ == "__main__":
    main()
