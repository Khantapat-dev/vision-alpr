
import unittest

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.routes.videos import (
    router as video_router,
    get_video_storage
)

from app.api.routes.recognition_control import (
    router as recognition_router
)

from app.schemas.recognition_control import (
    RecognitionStatus,
    RecognitionStatusResponse,
    RecognitionControlResponse
)

from app.services.recognition_manager import (
    RecognitionManager
)

from app.services.recognition_source import (
    RecognitionSourceError
)

from app.services.video_storage import (
    VideoStorageService
)


class VideoConcurrencyTests(unittest.TestCase):

    def setUp(self):

        self.temp_dir = TemporaryDirectory()

        self.addCleanup(
            self.temp_dir.cleanup
        )

        self.video_dir = Path(
            self.temp_dir.name
        )

        self.storage = VideoStorageService(
            video_dir=self.video_dir
        )

        with patch.object(
            self.storage,
            "_validate_video"
        ):

            self.video = self.storage.upload_video(
                filename="parking.mp4",
                file=BytesIO(b"video content")
            )

        self.filename = self.video.filename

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
            video_router,
            prefix="/api/v1"
        )

        self.app.include_router(
            recognition_router,
            prefix="/api/v1"
        )

        self.app.dependency_overrides[
            get_video_storage
        ] = lambda: self.storage

        self.start_entered = Event()

        self.delete_entered = Event()

        self.release_operation = Event()

        self.executor = ThreadPoolExecutor(
            max_workers=2
        )

        self.addCleanup(
            self.executor.shutdown,
            wait=True
        )

        self.addCleanup(
            self.release_operation.set
        )

    def start_request(self):

        with TestClient(self.app) as client:

            return client.post(
                "/api/v1/recognition/start",
                json={
                    "source_type": "video",
                    "source": self.filename,
                    "direction": "entry",
                    "frame_interval": 5,
                    "publish": False
                }
            )

    def delete_request(self):

        with TestClient(self.app) as client:

            return client.delete(
                f"/api/v1/videos/{self.filename}"
            )

    def test_start_before_delete(self):

        def start_side_effect(payload):

            self.start_entered.set()

            if not self.release_operation.wait(5):

                raise TimeoutError(
                    "Start operation timed out"
                )

            session = RecognitionStatusResponse(
                status=RecognitionStatus.STARTING,
                source=self.filename
            )

            self.manager.get_status.return_value = (
                session
            )

            return RecognitionControlResponse(
                message="Recognition session started",
                session=session
            )

        self.manager.start.side_effect = (
            start_side_effect
        )

        start_future = self.executor.submit(
            self.start_request
        )

        self.assertTrue(
            self.start_entered.wait(5)
        )

        delete_future = self.executor.submit(
            self.delete_request
        )

        try:

            # Delete should wait for the shared lock.

            with self.assertRaises(TimeoutError):

                delete_future.result(
                    timeout=0.2
                )

        finally:

            self.release_operation.set()

        start_response = start_future.result(
            timeout=5
        )

        delete_response = delete_future.result(
            timeout=5
        )

        self.assertEqual(
            start_response.status_code,
            202
        )

        self.assertEqual(
            delete_response.status_code,
            409
        )

        self.assertTrue(
            (self.video_dir / self.filename)
            .is_file()
        )

    def test_delete_before_start(self):

        original_delete = (
            self.storage.delete_video
        )

        def delete_side_effect(filename):

            self.delete_entered.set()

            if not self.release_operation.wait(5):

                raise TimeoutError(
                    "Delete operation timed out"
                )

            return original_delete(
                filename
            )

        def start_side_effect(payload):

            self.start_entered.set()

            path = (
                self.video_dir / payload.source
            )

            if not path.is_file():

                raise RecognitionSourceError(
                    "Video source not found"
                )

            return RecognitionControlResponse(
                message="Recognition session started",
                session=RecognitionStatusResponse(
                    status=RecognitionStatus.STARTING,
                    source=payload.source
                )
            )

        self.manager.start.side_effect = (
            start_side_effect
        )

        with patch.object(
            self.storage,
            "delete_video",
            side_effect=delete_side_effect
        ):

            delete_future = self.executor.submit(
                self.delete_request
            )

            self.assertTrue(
                self.delete_entered.wait(5)
            )

            start_future = self.executor.submit(
                self.start_request
            )

            try:

                with self.assertRaises(TimeoutError):

                    start_future.result(
                        timeout=0.2
                    )

                self.assertFalse(
                    self.start_entered.is_set()
                )

            finally:

                self.release_operation.set()

            delete_response = delete_future.result(
                timeout=5
            )

            start_response = start_future.result(
                timeout=5
            )

        self.assertEqual(
            delete_response.status_code,
            200
        )

        self.assertEqual(
            start_response.status_code,
            422
        )

        self.assertFalse(
            (self.video_dir / self.filename)
            .exists()
        )


if __name__ == "__main__":

    unittest.main()
