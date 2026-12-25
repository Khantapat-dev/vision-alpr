
from pathlib import Path
from time import perf_counter
import json

import cv2
import torch
import easyocr
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_DIR = (
    BASE_DIR / "samples" / "output" / "preprocessing"
)

OCR_MODEL_DIR = BASE_DIR / "weights" / "easyocr"

OUTPUT_PATH = (
    BASE_DIR
    / "samples"
    / "output"
    / "ocr_device_benchmark.json"
)

LANGUAGES = ["th", "en"]

VARIANTS = [
    "01_original",
    "06_sharpened"
]

WARMUP_ROUNDS = 3
BENCHMARK_ROUNDS = 5


def synchronize(device):

    if device == "mps":
        torch.mps.synchronize()


def create_reader(device):

    return easyocr.Reader(
        LANGUAGES,
        gpu="mps" if device == "mps" else False,
        model_storage_directory=str(OCR_MODEL_DIR),
        download_enabled=False,
        quantize=False
    )


def benchmark(reader, image, device):

    # Warm-up
    for _ in range(WARMUP_ROUNDS):

        reader.readtext(image)

        synchronize(device)

    times = []
    predictions = []

    # Measure OCR performance
    for index in range(BENCHMARK_ROUNDS):

        synchronize(device)

        start = perf_counter()

        results = reader.readtext(
            image,
            detail=1,
            paragraph=False
        )

        synchronize(device)

        elapsed_ms = (
            perf_counter() - start
        ) * 1000

        times.append(elapsed_ms)

        predictions.append([
            {
                "text": text,
                "confidence": float(confidence)
            }
            for _, text, confidence in results
        ])

        print(
            f"Round {index + 1}: "
            f"{elapsed_ms:.2f} ms"
        )

    average_ms = float(np.mean(times))

    return {
        "average_ms": average_ms,
        "median_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "images_per_second": 1000 / average_ms,
        "predictions": predictions,
        "times_ms": times
    }


print("=" * 65)
print("Vision - OCR Device Benchmark")
print("=" * 65)

print(f"PyTorch: {torch.__version__}")
print(f"MPS built: {torch.backends.mps.is_built()}")
print(f"MPS available: {torch.backends.mps.is_available()}")

devices = ["cpu"]

if torch.backends.mps.is_available():
    devices.append("mps")

print(f"Devices: {devices}")
print("Quantization: Disabled")

benchmark_results = []
errors = []

for device in devices:

    print("=" * 65)
    print(f"Initializing OCR on {device.upper()}")
    print("=" * 65)

    reader = None

    try:

        start = perf_counter()

        reader = create_reader(device)

        synchronize(device)

        init_time = perf_counter() - start

        print(f"Reader device: {reader.device}")
        print(f"Initialization: {init_time:.2f} seconds")

        for name in VARIANTS:

            image_path = INPUT_DIR / f"{name}.png"

            image = cv2.imread(str(image_path))

            if image is None:
                raise FileNotFoundError(image_path)

            print("-" * 65)
            print(f"Device: {device.upper()}")
            print(f"Method: {name}")
            print("-" * 65)

            result = benchmark(
                reader,
                image,
                device
            )

            result["device"] = device
            result["method"] = name
            result["initialization_seconds"] = init_time

            benchmark_results.append(result)

            print("-" * 65)

            for item in result["predictions"][0]:

                print(
                    f"Text: {item['text']} "
                    f"({item['confidence']:.2%})"
                )

            print(
                f"Average: "
                f"{result['average_ms']:.2f} ms"
            )

            print(
                f"Median: "
                f"{result['median_ms']:.2f} ms"
            )

            print(
                f"P95: "
                f"{result['p95_ms']:.2f} ms"
            )

            print(
                f"Images/sec: "
                f"{result['images_per_second']:.2f}"
            )

    except Exception as error:

        print(f"Benchmark failed on {device}")
        print(f"Error: {error}")

        errors.append({
            "device": device,
            "error": str(error)
        })

    finally:

        if reader is not None:
            del reader

        if device == "mps":
            torch.mps.empty_cache()


print("=" * 85)
print("OCR Device Comparison")
print("=" * 85)

print(
    f"{'Device':<10}"
    f"{'Method':<20}"
    f"{'Average':>12}"
    f"{'Median':>12}"
    f"{'P95':>12}"
    f"{'Images/s':>12}"
)

for item in benchmark_results:

    print(
        f"{item['device'].upper():<10}"
        f"{item['method']:<20}"
        f"{item['average_ms']:>12.2f}"
        f"{item['median_ms']:>12.2f}"
        f"{item['p95_ms']:>12.2f}"
        f"{item['images_per_second']:>12.2f}"
    )

print("=" * 85)
print("Speedup Comparison")
print("=" * 85)

for name in VARIANTS:

    cpu = next(
        (
            item for item in benchmark_results
            if item["device"] == "cpu"
            and item["method"] == name
        ),
        None
    )

    mps = next(
        (
            item for item in benchmark_results
            if item["device"] == "mps"
            and item["method"] == name
        ),
        None
    )

    if cpu is None or mps is None:
        print(f"{name}: Comparison unavailable")
        continue

    speedup = (
        cpu["average_ms"] / mps["average_ms"]
    )

    reduction = (
        1 - mps["average_ms"] / cpu["average_ms"]
    ) * 100

    print(f"Method: {name}")
    print(f"MPS speedup: {speedup:.2f}x")
    print(f"Latency reduction: {reduction:.2f}%")
    print("-" * 65)

report = {
    "engine": "EasyOCR",
    "quantization": False,
    "warmup_rounds": WARMUP_ROUNDS,
    "benchmark_rounds": BENCHMARK_ROUNDS,
    "results": benchmark_results,
    "errors": errors
}

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

with OUTPUT_PATH.open("w", encoding="utf-8") as file:

    json.dump(
        report,
        file,
        indent=4,
        ensure_ascii=False
    )

print(f"Saved: {OUTPUT_PATH}")
print("OCR Device Benchmark finished!")
