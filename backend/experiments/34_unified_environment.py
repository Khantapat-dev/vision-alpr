
import sys
import platform

import cv2
import numpy as np
import torch
import ultralytics
import paddle
import paddleocr

from ultralytics import YOLO
from paddleocr import PaddleOCR


def main():

    print("=" * 70)
    print("Vision - Unified AI Environment")
    print("=" * 70)

    print(f"Python: {platform.python_version()}")
    print(f"Executable: {sys.executable}")
    print(f"Platform: {platform.system()}")
    print(f"Architecture: {platform.machine()}")

    print("=" * 70)
    print("Library Versions")
    print("=" * 70)

    print(f"OpenCV: {cv2.__version__}")
    print(f"NumPy: {np.__version__}")
    print(f"PyTorch: {torch.__version__}")
    print(f"Ultralytics: {ultralytics.__version__}")
    print(f"PaddlePaddle: {paddle.__version__}")
    print(f"PaddleOCR: {paddleocr.__version__}")

    print("=" * 70)
    print("PyTorch Device Test")
    print("=" * 70)

    mps_available = (
        torch.backends.mps.is_available()
    )

    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"MPS built: {torch.backends.mps.is_built()}")
    print(f"MPS available: {mps_available}")

    torch_device = (
        "mps" if mps_available else "cpu"
    )

    print(f"Selected device: {torch_device}")

    torch_a = torch.tensor(
        [1.0, 2.0, 3.0],
        device=torch_device
    )

    torch_b = torch.tensor(
        [4.0, 5.0, 6.0],
        device=torch_device
    )

    torch_result = torch_a + torch_b

    print(f"Tensor result: {torch_result}")
    print(f"Tensor device: {torch_result.device}")

    assert torch_result.cpu().tolist() == [
        5.0, 7.0, 9.0
    ]

    print("PyTorch test: PASS")

    print("=" * 70)
    print("PaddlePaddle Device Test")
    print("=" * 70)

    paddle.set_device("cpu")

    print(f"CUDA compiled: {paddle.is_compiled_with_cuda()}")
    print(f"Selected device: {paddle.get_device()}")

    paddle_a = paddle.to_tensor(
        [1.0, 2.0, 3.0]
    )

    paddle_b = paddle.to_tensor(
        [4.0, 5.0, 6.0]
    )

    paddle_result = paddle_a + paddle_b

    print(f"Tensor result: {paddle_result.numpy()}")

    assert paddle_result.numpy().tolist() == [
        5.0, 7.0, 9.0
    ]

    print("PaddlePaddle test: PASS")

    print("=" * 70)
    print("OpenCV Test")
    print("=" * 70)

    image = np.zeros(
        (480, 640, 3),
        dtype=np.uint8
    )

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    print(f"Original shape: {image.shape}")
    print(f"Grayscale shape: {gray.shape}")

    assert gray.shape == (480, 640)

    print("OpenCV test: PASS")

    print("=" * 70)
    print("Unified Environment Summary")
    print("=" * 70)

    print("YOLO import: PASS")
    print("PaddleOCR import: PASS")
    print("PyTorch computation: PASS")
    print("PaddlePaddle computation: PASS")
    print("OpenCV processing: PASS")

    print(f"Detection device: {torch_device}")
    print("OCR device: cpu")

    print("All environment tests passed!")
    print("=" * 70)


if __name__ == "__main__":
    main()
