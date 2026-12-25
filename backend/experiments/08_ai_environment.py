
import platform

import cv2
import numpy as np
import torch
import ultralytics

print("=" * 50)
print("Vision - AI Environment")
print("=" * 50)

print(f"Python: {platform.python_version()}")
print(f"Architecture: {platform.machine()}")
print(f"OpenCV: {cv2.__version__}")
print(f"NumPy: {np.__version__}")
print(f"PyTorch: {torch.__version__}")
print(f"Ultralytics: {ultralytics.__version__}")

print("-" * 50)
print("Hardware Acceleration")
print("-" * 50)

print(f"CUDA available: {torch.cuda.is_available()}")
print(f"MPS built: {torch.backends.mps.is_built()}")
print(f"MPS available: {torch.backends.mps.is_available()}")

if torch.backends.mps.is_available():
    device = torch.device("mps")

elif torch.cuda.is_available():
    device = torch.device("cuda")

else:
    device = torch.device("cpu")

print(f"Selected device: {device}")

# Test tensor calculation
a = torch.tensor([1.0, 2.0, 3.0], device=device)
b = torch.tensor([4.0, 5.0, 6.0], device=device)

result = a + b

print("-" * 50)
print("Tensor Test")
print("-" * 50)

print(f"Tensor A: {a}")
print(f"Tensor B: {b}")
print(f"Result: {result}")
print(f"Result device: {result.device}")

print("=" * 50)
print("AI Environment Ready!")
print("=" * 50)
