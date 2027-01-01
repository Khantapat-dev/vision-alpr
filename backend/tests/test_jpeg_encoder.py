
import unittest

from unittest.mock import patch

import cv2
import numpy as np

from app.services.jpeg_encoder import (
    JPEGEncoder,
    JPEGEncodingError
)


class FakeClock:

    def __init__(self):

        self.current_time = 0.0

    def __call__(self):

        return self.current_time

    def advance(self, seconds: float):

        self.current_time += seconds


class TestJPEGEncoder(unittest.TestCase):

    def setUp(self):

        self.clock = FakeClock()

        self.encoder = JPEGEncoder(
            max_fps=15,
            quality=80,
            max_width=1280,
            clock=self.clock
        )

        self.frame = np.full(
            (540, 960, 3),
            128,
            dtype=np.uint8
        )

    # --------------------------------------------------
    # Configuration
    # --------------------------------------------------

    def test_invalid_max_fps(self):

        for value in [
            0,
            -1,
            float("nan"),
            float("inf")
        ]:

            with self.subTest(value=value):

                with self.assertRaises(ValueError):

                    JPEGEncoder(max_fps=value)

    def test_invalid_quality(self):

        for value in [0, 101]:

            with self.subTest(value=value):

                with self.assertRaises(ValueError):

                    JPEGEncoder(quality=value)

    def test_invalid_max_width(self):

        with self.assertRaises(ValueError):

            JPEGEncoder(max_width=0)

    # --------------------------------------------------
    # JPEG Encoding
    # --------------------------------------------------

    def test_encode_frame(self):

        result = self.encoder.encode(
            self.frame
        )

        self.assertIsNotNone(result)

        self.assertIsInstance(
            result.jpeg_bytes,
            bytes
        )

        self.assertGreater(
            len(result.jpeg_bytes),
            0
        )

        self.assertEqual(result.width, 960)

        self.assertEqual(result.height, 540)

    def test_jpeg_signature(self):

        result = self.encoder.encode(
            self.frame
        )

        self.assertTrue(
            result.jpeg_bytes.startswith(
                b"\xff\xd8"
            )
        )

        self.assertTrue(
            result.jpeg_bytes.endswith(
                b"\xff\xd9"
            )
        )

    def test_encoded_frame_can_be_decoded(self):

        result = self.encoder.encode(
            self.frame
        )

        buffer = np.frombuffer(
            result.jpeg_bytes,
            dtype=np.uint8
        )

        decoded = cv2.imdecode(
            buffer,
            cv2.IMREAD_COLOR
        )

        self.assertIsNotNone(decoded)

        self.assertEqual(
            decoded.shape,
            self.frame.shape
        )

    def test_original_frame_is_unchanged(self):

        original = self.frame.copy()

        self.encoder.encode(
            self.frame
        )

        np.testing.assert_array_equal(
            self.frame,
            original
        )

    # --------------------------------------------------
    # Frame Resizing
    # --------------------------------------------------

    def test_resize_large_frame(self):

        large_frame = np.zeros(
            (1080, 1920, 3),
            dtype=np.uint8
        )

        result = self.encoder.encode(
            large_frame
        )

        self.assertEqual(result.width, 1280)

        self.assertEqual(result.height, 720)

    def test_small_frame_is_not_upscaled(self):

        small_frame = np.zeros(
            (240, 320, 3),
            dtype=np.uint8
        )

        result = self.encoder.encode(
            small_frame
        )

        self.assertEqual(result.width, 320)

        self.assertEqual(result.height, 240)

    def test_exact_max_width_is_unchanged(self):

        frame = np.zeros(
            (720, 1280, 3),
            dtype=np.uint8
        )

        result = self.encoder.encode(frame)

        self.assertEqual(result.width, 1280)

        self.assertEqual(result.height, 720)

    def test_resize_preserves_aspect_ratio(self):

        frame = np.zeros(
            (1440, 2560, 3),
            dtype=np.uint8
        )

        result = self.encoder.encode(frame)

        original_ratio = 2560 / 1440

        encoded_ratio = (
            result.width / result.height
        )

        self.assertAlmostEqual(
            original_ratio,
            encoded_ratio,
            places=3
        )

    # --------------------------------------------------
    # FPS Limiting
    # --------------------------------------------------

    def test_first_frame_is_always_encoded(self):

        self.assertTrue(
            self.encoder.should_encode()
        )

        result = self.encoder.encode(
            self.frame
        )

        self.assertIsNotNone(result)

    def test_skip_frame_before_interval(self):

        self.encoder.encode(self.frame)

        self.clock.advance(0.01)

        result = self.encoder.encode(
            self.frame
        )

        self.assertIsNone(result)

    def test_encode_after_interval(self):

        self.encoder.encode(self.frame)

        self.clock.advance(
            self.encoder.frame_interval
        )

        result = self.encoder.encode(
            self.frame
        )

        self.assertIsNotNone(result)

    def test_skipped_frame_does_not_encode(self):

        self.encoder.encode(self.frame)

        with patch(
            "app.services.jpeg_encoder.cv2.imencode"
        ) as mock_encode:

            result = self.encoder.encode(
                self.frame
            )

            self.assertIsNone(result)

            mock_encode.assert_not_called()

    def test_force_encoding_bypasses_limit(self):

        self.encoder.encode(self.frame)

        result = self.encoder.encode(
            self.frame,
            force=True
        )

        self.assertIsNotNone(result)

    def test_reset_allows_immediate_encoding(self):

        self.encoder.encode(self.frame)

        self.assertFalse(
            self.encoder.should_encode()
        )

        self.encoder.reset()

        self.assertTrue(
            self.encoder.should_encode()
        )

        result = self.encoder.encode(
            self.frame
        )

        self.assertIsNotNone(result)

    # --------------------------------------------------
    # Invalid Input
    # --------------------------------------------------

    def test_reject_empty_frame(self):

        frame = np.empty(
            (0, 0, 3),
            dtype=np.uint8
        )

        with self.assertRaises(
            JPEGEncodingError
        ):

            self.encoder.encode(frame)

    def test_reject_non_numpy_frame(self):

        with self.assertRaises(
            JPEGEncodingError
        ):

            self.encoder.encode(None)

    def test_reject_invalid_data_type(self):

        frame = np.zeros(
            (100, 100, 3),
            dtype=np.float32
        )

        with self.assertRaises(
            JPEGEncodingError
        ):

            self.encoder.encode(frame)

    def test_reject_invalid_channels(self):

        frames = [
            np.zeros(
                (100, 100),
                dtype=np.uint8
            ),
            np.zeros(
                (100, 100, 4),
                dtype=np.uint8
            )
        ]

        for frame in frames:

            with self.subTest(
                shape=frame.shape
            ):

                with self.assertRaises(
                    JPEGEncodingError
                ):

                    self.encoder.encode(frame)

    # --------------------------------------------------
    # Error Handling
    # --------------------------------------------------

    def test_encoding_failure(self):

        with patch(
            "app.services.jpeg_encoder.cv2.imencode",
            return_value=(
                False,
                np.array([], dtype=np.uint8)
            )
        ):

            with self.assertRaises(
                JPEGEncodingError
            ):

                self.encoder.encode(
                    self.frame
                )

    def test_opencv_error_is_wrapped(self):

        with patch(
            "app.services.jpeg_encoder.cv2.imencode",
            side_effect=cv2.error(
                "Simulated encoding error"
            )
        ):

            with self.assertRaises(
                JPEGEncodingError
            ):

                self.encoder.encode(
                    self.frame
                )

    def test_failed_encoding_does_not_consume_interval(
        self
    ):

        with patch(
            "app.services.jpeg_encoder.cv2.imencode",
            return_value=(False, None)
        ):

            with self.assertRaises(
                JPEGEncodingError
            ):

                self.encoder.encode(
                    self.frame
                )

        self.assertTrue(
            self.encoder.should_encode()
        )

        result = self.encoder.encode(
            self.frame
        )

        self.assertIsNotNone(result)


if __name__ == "__main__":

    unittest.main()
