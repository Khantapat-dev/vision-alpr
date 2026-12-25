
from pathlib import Path
from time import perf_counter
import json

from paddleocr import PaddleOCR

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_DIR = (
    BASE_DIR / "samples" / "output" / "preprocessing"
)

OUTPUT_DIR = (
    BASE_DIR / "samples" / "output" / "paddle_ocr"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

VARIANTS = [
    "01_original",
    "06_sharpened"
]

print("=" * 65)
print("Vision - Basic Thai PaddleOCR")
print("=" * 65)

print("Initializing PaddleOCR...")

start = perf_counter()

ocr = PaddleOCR(
    lang="th",
    ocr_version="PP-OCRv5",
    device="cpu",
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
    enable_mkldnn=False
)

init_time = perf_counter() - start

print(
    f"Initialization time: "
    f"{init_time:.2f} seconds"
)

all_results = []

for name in VARIANTS:

    image_path = INPUT_DIR / f"{name}.png"

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    print("=" * 65)
    print(f"Method: {name}")
    print("=" * 65)

    # Warm-up
    list(ocr.predict(input=str(image_path)))

    # OCR inference
    start = perf_counter()

    results = list(
        ocr.predict(input=str(image_path))
    )

    elapsed_ms = (
        perf_counter() - start
    ) * 1000

    predictions = []

    for result in results:

        data = result.json["res"]

        texts = data["rec_texts"]
        scores = data["rec_scores"]
        polygons = data["rec_polys"]

        print(f"Detected regions: {len(texts)}")

        for index, (text, score, polygon) in enumerate(
            zip(texts, scores, polygons),
            start=1
        ):

            print("-" * 65)
            print(f"Region: {index}")
            print(f"Text: {text}")
            print(f"Confidence: {score:.2%}")
            print(f"Polygon: {polygon}")

            predictions.append({
                "text": text,
                "confidence": float(score),
                "polygon": (
                    polygon.tolist()
                    if hasattr(polygon, "tolist")
                    else polygon
                )
            })

        # Save visualization
        result.save_to_img(
            save_path=str(OUTPUT_DIR)
        )

        # Save original PaddleOCR result
        result.save_to_json(
            save_path=str(OUTPUT_DIR)
        )

    print("-" * 65)
    print(f"OCR time: {elapsed_ms:.2f} ms")

    all_results.append({
        "method": name,
        "processing_time_ms": elapsed_ms,
        "predictions": predictions
    })

report = {
    "engine": "PaddleOCR",
    "ocr_version": "PP-OCRv5",
    "language": "th",
    "device": "cpu",
    "initialization_seconds": init_time,
    "results": all_results
}

report_path = OUTPUT_DIR / "summary.json"

with report_path.open(
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        report,
        file,
        indent=4,
        ensure_ascii=False
    )

print("=" * 65)
print(f"Saved results: {OUTPUT_DIR}")
print("PaddleOCR experiment completed!")
print("=" * 65)
