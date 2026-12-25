
from pathlib import Path
from time import perf_counter
from importlib.metadata import version

import cv2
import torch
import easyocr

BASE_DIR = Path(__file__).resolve().parents[2]

OCR_MODEL_DIR = BASE_DIR / "weights" / "easyocr"

OCR_MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

print("=" * 50)
print("Vision - OCR Environment")
print("=" * 50)

print(f"OpenCV: {cv2.__version__}")
print(f"PyTorch: {torch.__version__}")
print(f"EasyOCR: {version('easyocr')}")

print("-" * 50)
print("Hardware Acceleration")
print("-" * 50)

print(f"CUDA available: {torch.cuda.is_available()}")
print(f"MPS available: {torch.backends.mps.is_available()}")

# Start with CPU for compatibility
device = "cpu"

print(f"Selected OCR device: {device}")

print("-" * 50)
print("Initializing OCR Reader...")
print("-" * 50)

start = perf_counter()

reader = easyocr.Reader(
    ["th", "en"],
    gpu=False,
    model_storage_directory=str(OCR_MODEL_DIR),
    download_enabled=True
)

elapsed = perf_counter() - start

print("=" * 50)
print("OCR Environment Ready!")
print("=" * 50)

print("Languages: th, en")
print(f"Device: {reader.device}")
print(f"Initialization time: {elapsed:.2f} seconds")
print(f"Model directory: {OCR_MODEL_DIR}")

print("=" * 50)
