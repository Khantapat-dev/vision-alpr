
import platform
import sys
from importlib.metadata import version

import paddle
import paddleocr

print("=" * 60)
print("Vision - PaddleOCR Environment")
print("=" * 60)

print(f"Python: {sys.version.split()[0]}")
print(f"Architecture: {platform.machine()}")
print(f"Platform: {platform.system()}")

print("-" * 60)
print("Package Versions")
print("-" * 60)

print(f"PaddlePaddle: {paddle.__version__}")
print(f"PaddleOCR: {version('paddleocr')}")

print("-" * 60)
print("Hardware Acceleration")
print("-" * 60)

print(f"CUDA available: {paddle.is_compiled_with_cuda()}")
print(f"Current device: {paddle.device.get_device()}")

paddle.set_device("cpu")

print("-" * 60)
print("Tensor Test")
print("-" * 60)

a = paddle.to_tensor(
    [1.0, 2.0, 3.0],
    dtype="float32"
)

b = paddle.to_tensor(
    [4.0, 5.0, 6.0],
    dtype="float32"
)

result = a + b

print(f"Tensor A: {a.numpy()}")
print(f"Tensor B: {b.numpy()}")
print(f"Result: {result.numpy()}")

print("-" * 60)
print("PaddlePaddle System Check")
print("-" * 60)

paddle.utils.run_check()

print("=" * 60)
print("PaddleOCR Environment Ready!")
print("=" * 60)
