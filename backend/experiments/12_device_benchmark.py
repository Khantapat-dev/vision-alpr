
from pathlib import Path
from time import perf_counter
import json

import cv2
import numpy as np
import torch
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = BASE_DIR / "weights" / "yolo11n.pt"
IMAGE_PATH = BASE_DIR / "samples" / "images" / "car.jpg"
OUTPUT_PATH = (
    BASE_DIR / "samples" / "output" / "benchmark.json"
)

WARMUP_ROUNDS = 10
BENCHMARK_ROUNDS = 100
IMAGE_SIZE = 640
CONFIDENCE = 0.25
IOU = 0.45

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")


def synchronize(device):
    if device == "mps":
        torch.mps.synchronize()

    elif device == "cuda":
        torch.cuda.synchronize()


def benchmark(device):
    print("=" * 60)
    print(f"Benchmarking: {device.upper()}")
    print("=" * 60)

    model = YOLO(str(MODEL_PATH))
    model.to(device)

    def predict():
        return model.predict(
            source=image,
            device=device,
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE,
            iou=IOU,
            half=False,
            verbose=False
        )

    # Warm-up
    print(f"Warm-up: {WARMUP_ROUNDS} rounds")

    for _ in range(WARMUP_ROUNDS):
        predict()

    synchronize(device)

    # Benchmark
    print(f"Benchmark: {BENCHMARK_ROUNDS} rounds")

    times = []
    object_count = 0

    for index in range(BENCHMARK_ROUNDS):

        synchronize(device)

        start = perf_counter()

        results = predict()

        synchronize(device)

        elapsed_ms = (
            perf_counter() - start
        ) * 1000

        times.append(elapsed_ms)

        object_count = len(results[0].boxes)

        if (index + 1) % 20 == 0:
            print(
                f"Progress: {index + 1}"
                f"/{BENCHMARK_ROUNDS}"
            )

    # Calculate statistics
    avg_ms = float(np.mean(times))

    stats = {
        "device": device,
        "rounds": BENCHMARK_ROUNDS,
        "average_ms": avg_ms,
        "min_ms": float(np.min(times)),
        "max_ms": float(np.max(times)),
        "median_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "std_ms": float(np.std(times)),
        "fps": 1000 / avg_ms,
        "detected_objects": object_count
    }

    print("-" * 60)
    print(f"Average: {stats['average_ms']:.2f} ms")
    print(f"Minimum: {stats['min_ms']:.2f} ms")
    print(f"Maximum: {stats['max_ms']:.2f} ms")
    print(f"Median: {stats['median_ms']:.2f} ms")
    print(f"P95: {stats['p95_ms']:.2f} ms")
    print(f"Std Dev: {stats['std_ms']:.2f} ms")
    print(f"Prediction FPS: {stats['fps']:.2f}")
    print(f"Detected objects: {object_count}")

    return stats


# Available devices
devices = ["cpu"]

if torch.backends.mps.is_available():
    devices.append("mps")

elif torch.cuda.is_available():
    devices.append("cuda")


# Run benchmark
results = {}

for device in devices:
    results[device] = benchmark(device)


# Compare results
print("=" * 60)
print("Benchmark Comparison")
print("=" * 60)

print(
    f"{'Device':<10}"
    f"{'Average':>12}"
    f"{'Median':>12}"
    f"{'P95':>12}"
    f"{'FPS':>12}"
)

for device, stats in results.items():
    print(
        f"{device.upper():<10}"
        f"{stats['average_ms']:>9.2f} ms"
        f"{stats['median_ms']:>9.2f} ms"
        f"{stats['p95_ms']:>9.2f} ms"
        f"{stats['fps']:>12.2f}"
    )


# Calculate GPU speedup
gpu_device = next(
    (d for d in devices if d != "cpu"),
    None
)

if gpu_device:
    cpu_ms = results["cpu"]["average_ms"]
    gpu_ms = results[gpu_device]["average_ms"]

    speedup = cpu_ms / gpu_ms

    reduction = (
        (cpu_ms - gpu_ms) / cpu_ms
    ) * 100

    print("-" * 60)
    print(f"GPU speedup: {speedup:.2f}x")
    print(f"Latency reduction: {reduction:.2f}%")


# Save benchmark results
report = {
    "model": MODEL_PATH.name,
    "image": IMAGE_PATH.name,
    "image_shape": list(image.shape),
    "image_size": IMAGE_SIZE,
    "confidence": CONFIDENCE,
    "iou": IOU,
    "precision": "FP32",
    "warmup_rounds": WARMUP_ROUNDS,
    "benchmark_rounds": BENCHMARK_ROUNDS,
    "results": results
}

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

with OUTPUT_PATH.open("w", encoding="utf-8") as file:
    json.dump(report, file, indent=4)

print("=" * 60)
print(f"Saved benchmark: {OUTPUT_PATH}")
print("Benchmark completed!")
