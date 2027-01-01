
import unittest

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from app.services.video_storage import (
    VideoStorageService,
    VideoStorageError,
    VideoTooLargeError,
    VideoNotFoundError
)


class VideoStorageTests(unittest.TestCase):

    def setUp(self):

        self.temp_dir = TemporaryDirectory()

        self.addCleanup(
            self.temp_dir.cleanup
        )

        self.video_dir = Path(
            self.temp_dir.name
        )

        self.storage = VideoStorageService(
            video_dir=self.video_dir,
            max_upload_size=1024
        )

        self.sample = (
            self.video_dir / "car.mp4"
        )

        self.sample.write_bytes(
            b"sample video"
        )

        validator = patch.object(
            self.storage,
            "_validate_video"
        )

        self.validate_video = validator.start()

        self.addCleanup(
            validator.stop
        )

    def upload(
        self,
        filename="parking.mp4",
        content=b"video content"
    ):

        return self.storage.upload_video(
            filename=filename,
            file=BytesIO(content)
        )

    def test_list_sample_video(self):

        result = self.storage.list_videos()

        self.assertEqual(result.total, 1)

        video = result.items[0]

        self.assertEqual(
            video.filename,
            "car.mp4"
        )

        self.assertFalse(
            video.is_uploaded
        )

    def test_upload_video(self):

        video = self.upload()

        self.assertTrue(
            video.is_uploaded
        )

        self.assertEqual(
            video.display_name,
            "parking.mp4"
        )

        self.assertEqual(
            video.extension,
            ".mp4"
        )

        self.assertEqual(
            video.size_bytes,
            len(b"video content")
        )

        self.assertTrue(
            (self.video_dir / video.filename)
            .is_file()
        )

        self.validate_video.assert_called_once()

    def test_duplicate_filename(self):

        first = self.upload()

        second = self.upload()

        self.assertNotEqual(
            first.filename,
            second.filename
        )

        self.assertEqual(
            self.storage.list_videos().total,
            3
        )

    def test_get_video(self):

        uploaded = self.upload()

        result = self.storage.get_video(
            uploaded.filename
        )

        self.assertEqual(
            result,
            uploaded
        )

    def test_get_missing_video(self):

        with self.assertRaises(
            VideoNotFoundError
        ):

            self.storage.get_video(
                "missing.mp4"
            )

    def test_invalid_filename(self):

        filenames = [
            "",
            "../unsafe.mp4",
            "/tmp/unsafe.mp4",
            "folder\\unsafe.mp4",
            ".hidden.mp4",
            "invalid\x00.mp4",
            "document.txt"
        ]

        for filename in filenames:

            with self.subTest(
                filename=filename
            ):

                with self.assertRaises(
                    VideoStorageError
                ):

                    self.upload(filename)

    def test_filename_too_long(self):

        with self.assertRaises(
            VideoStorageError
        ):

            self.upload(
                filename="a" * 181 + ".mp4"
            )

    def test_empty_video(self):

        with self.assertRaises(
            VideoStorageError
        ):

            self.upload(
                content=b""
            )

    def test_maximum_upload_size(self):

        with self.assertRaises(
            VideoTooLargeError
        ):

            self.upload(
                content=b"x" * 1025
            )

    def test_exact_maximum_upload_size(self):

        video = self.upload(
            content=b"x" * 1024
        )

        self.assertEqual(
            video.size_bytes,
            1024
        )

    def test_invalid_video_cleanup(self):

        self.validate_video.side_effect = (
            VideoStorageError(
                "Invalid video"
            )
        )

        with self.assertRaises(
            VideoStorageError
        ):

            self.upload()

        self.assertEqual(
            list(self.video_dir.iterdir()),
            [self.sample]
        )

    def test_oversized_video_cleanup(self):

        with self.assertRaises(
            VideoTooLargeError
        ):

            self.upload(
                content=b"x" * 2048
            )

        self.assertEqual(
            list(self.video_dir.iterdir()),
            [self.sample]
        )

    def test_delete_sample_video_blocked(self):

        with self.assertRaises(
            VideoStorageError
        ):

            self.storage.delete_video(
                "car.mp4"
            )

        self.assertTrue(
            self.sample.is_file()
        )

    def test_delete_uploaded_video(self):

        video = self.upload()

        deleted = self.storage.delete_video(
            video.filename
        )

        self.assertEqual(
            deleted,
            video.filename
        )

        self.assertFalse(
            (self.video_dir / video.filename)
            .exists()
        )

    def test_delete_missing_video(self):

        with self.assertRaises(
            VideoNotFoundError
        ):

            self.storage.delete_video(
                "missing.mp4"
            )

    def test_list_ignores_invalid_files(self):

        (
            self.video_dir / "document.txt"
        ).write_bytes(b"text")

        (
            self.video_dir / ".upload-temp.mp4"
        ).write_bytes(b"temporary")

        (
            self.video_dir / "folder.mp4"
        ).mkdir()

        (
            self.video_dir / "linked.mp4"
        ).symlink_to(self.sample)

        result = self.storage.list_videos()

        self.assertEqual(
            result.total,
            1
        )

        self.assertEqual(
            result.items[0].filename,
            "car.mp4"
        )

    def test_symbolic_link_rejected(self):

        link = (
            self.video_dir / "linked.mp4"
        )

        link.symlink_to(self.sample)

        with self.assertRaises(
            VideoStorageError
        ):

            self.storage.get_video(
                link.name
            )


if __name__ == "__main__":

    unittest.main()
