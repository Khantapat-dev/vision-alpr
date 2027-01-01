
import unittest

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.routes.videos import (
    router,
    get_video_storage
)

from app.schemas.recognition_control import (
    RecognitionStatus,
    RecognitionStatusResponse
)

from app.services.recognition_manager import (
    RecognitionManager
)

from app.services.video_storage import (
    VideoStorageService,
    VideoStorageError
)


class VideoAPITests(unittest.TestCase):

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

        (
            self.video_dir / "car.mp4"
        ).write_bytes(b"sample video")

        validator = patch.object(
            self.storage,
            "_validate_video"
        )

        self.validate_video = validator.start()

        self.addCleanup(
            validator.stop
        )

        self.manager = Mock(
            spec=RecognitionManager
        )

        self.manager.get_status.return_value = (
            RecognitionStatusResponse()
        )

        self.app = FastAPI()

        self.app.state.recognition_manager = (
            self.manager
        )

        self.app.include_router(
            router,
            prefix="/api/v1"
        )

        self.app.dependency_overrides[
            get_video_storage
        ] = lambda: self.storage

        self.client = TestClient(
            self.app
        )

        self.addCleanup(
            self.client.close
        )

        self.base_url = "/api/v1/videos"

    def upload(
        self,
        filename="parking.mp4",
        content=b"video content"
    ):

        return self.client.post(
            f"{self.base_url}/upload",
            files={
                "file": (
                    filename,
                    content,
                    "video/mp4"
                )
            }
        )

    def create_uploaded_video(self):

        return self.storage.upload_video(
            filename="parking.mp4",
            file=BytesIO(
                b"video content"
            )
        )

    def test_list_videos(self):

        response = self.client.get(
            self.base_url
        )

        self.assertEqual(
            response.status_code,
            200
        )

        self.assertEqual(
            response.json()["total"],
            1
        )

    def test_upload_video(self):

        response = self.upload()

        self.assertEqual(
            response.status_code,
            201
        )

        video = response.json()["video"]

        self.assertTrue(
            video["is_uploaded"]
        )

        self.assertEqual(
            video["display_name"],
            "parking.mp4"
        )

    def test_upload_invalid_extension(self):

        response = self.upload(
            filename="document.txt"
        )

        self.assertEqual(
            response.status_code,
            422
        )

    def test_upload_invalid_content(self):

        self.validate_video.side_effect = (
            VideoStorageError(
                "Invalid video content"
            )
        )

        response = self.upload()

        self.assertEqual(
            response.status_code,
            422
        )

    def test_upload_empty_video(self):

        response = self.upload(
            content=b""
        )

        self.assertEqual(
            response.status_code,
            422
        )

    def test_upload_too_large(self):

        response = self.upload(
            content=b"x" * 1025
        )

        self.assertEqual(
            response.status_code,
            413
        )

    def test_upload_missing_file(self):

        response = self.client.post(
            f"{self.base_url}/upload"
        )

        self.assertEqual(
            response.status_code,
            422
        )

    def test_get_video(self):

        video = self.create_uploaded_video()

        response = self.client.get(
            f"{self.base_url}/{video.filename}"
        )

        self.assertEqual(
            response.status_code,
            200
        )

        self.assertEqual(
            response.json()["filename"],
            video.filename
        )

    def test_get_missing_video(self):

        response = self.client.get(
            f"{self.base_url}/missing.mp4"
        )

        self.assertEqual(
            response.status_code,
            404
        )

    def test_delete_sample_video_blocked(self):

        response = self.client.delete(
            f"{self.base_url}/car.mp4"
        )

        self.assertEqual(
            response.status_code,
            422
        )

    def test_delete_uploaded_video(self):

        video = self.create_uploaded_video()

        response = self.client.delete(
            f"{self.base_url}/{video.filename}"
        )

        self.assertEqual(
            response.status_code,
            200
        )

        self.assertFalse(
            (self.video_dir / video.filename)
            .exists()
        )

    def test_delete_missing_video(self):

        response = self.client.delete(
            f"{self.base_url}/missing.mp4"
        )

        self.assertEqual(
            response.status_code,
            404
        )

    def test_delete_active_video_blocked(self):

        video = self.create_uploaded_video()

        statuses = [
            RecognitionStatus.STARTING,
            RecognitionStatus.RUNNING,
            RecognitionStatus.STOPPING
        ]

        for recognition_status in statuses:

            with self.subTest(
                status=recognition_status
            ):

                self.manager.get_status.return_value = (
                    RecognitionStatusResponse(
                        status=recognition_status,
                        source=video.filename
                    )
                )

                response = self.client.delete(
                    f"{self.base_url}/{video.filename}"
                )

                self.assertEqual(
                    response.status_code,
                    409
                )

                self.assertTrue(
                    (
                        self.video_dir
                        / video.filename
                    ).is_file()
                )

    def test_delete_inactive_video_allowed(self):

        statuses = [
            RecognitionStatus.STOPPED,
            RecognitionStatus.COMPLETED,
            RecognitionStatus.FAILED
        ]

        for recognition_status in statuses:

            with self.subTest(
                status=recognition_status
            ):

                video = (
                    self.create_uploaded_video()
                )

                self.manager.get_status.return_value = (
                    RecognitionStatusResponse(
                        status=recognition_status,
                        source=video.filename
                    )
                )

                response = self.client.delete(
                    f"{self.base_url}/{video.filename}"
                )

                self.assertEqual(
                    response.status_code,
                    200
                )

    def test_delete_unrelated_video_allowed(self):

        video = self.create_uploaded_video()

        self.manager.get_status.return_value = (
            RecognitionStatusResponse(
                status=RecognitionStatus.RUNNING,
                source="car.mp4"
            )
        )

        response = self.client.delete(
            f"{self.base_url}/{video.filename}"
        )

        self.assertEqual(
            response.status_code,
            200
        )


if __name__ == "__main__":

    unittest.main()
