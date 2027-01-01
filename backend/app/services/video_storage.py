
import re
import tempfile

from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO
from uuid import uuid4

import cv2

from app.core.config import settings

from app.schemas.video_api import (
    VideoResponse,
    VideoListResponse
)

from app.services.recognition_source import (
    SUPPORTED_VIDEO_EXTENSIONS
)


CHUNK_SIZE = 1024 * 1024

UPLOADED_FILENAME_PATTERN = re.compile(
    r"^[0-9a-f]{8}-"
    r"[0-9a-f]{4}-"
    r"4[0-9a-f]{3}-"
    r"[89ab][0-9a-f]{3}-"
    r"[0-9a-f]{12}_(.+)$"
)


class VideoStorageError(ValueError):

    pass


class VideoTooLargeError(VideoStorageError):

    pass


class VideoNotFoundError(VideoStorageError):

    pass


class VideoStorageService:

    def __init__(
        self,
        video_dir: Path | None = None,
        max_upload_size: int | None = None
    ):

        self.video_dir = (
            video_dir
            if video_dir is not None
            else settings.recognition_video_dir
        ).expanduser().resolve()

        self.max_upload_size = (
            max_upload_size
            if max_upload_size is not None
            else settings.video_max_upload_size_bytes
        )

        if self.max_upload_size <= 0:

            raise ValueError(
                "Maximum upload size must be positive"
            )

        self.video_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    # Filename Validation

    def _validate_filename(
        self,
        filename: str
    ) -> str:

        filename = filename.strip()

        if (
            not filename
            or filename in (".", "..")
            or filename.startswith(".")
            or "/" in filename
            or "\\" in filename
            or any(
                ord(char) < 32
                for char in filename
            )
            or Path(filename).is_absolute()
        ):

            raise VideoStorageError(
                "Invalid video filename"
            )

        extension = Path(filename).suffix.lower()

        if extension not in SUPPORTED_VIDEO_EXTENSIONS:

            raise VideoStorageError(
                f"Unsupported video extension: {extension}"
            )

        return filename

    # Resolve Video Path

    def _resolve_video_path(
        self,
        filename: str
    ) -> Path:

        filename = self._validate_filename(
            filename
        )

        candidate = self.video_dir / filename

        if candidate.is_symlink():

            raise VideoStorageError(
                "Symbolic links are not supported"
            )

        path = candidate.resolve()

        if not path.is_relative_to(
            self.video_dir
        ):

            raise VideoStorageError(
                "Video is outside the allowed directory"
            )

        if not path.is_file():

            raise VideoNotFoundError(
                f"Video not found: {filename}"
            )

        return path

    # Video Content Validation

    def _validate_video(
        self,
        path: Path
    ) -> None:

        capture = cv2.VideoCapture(
            str(path)
        )

        try:

            if not capture.isOpened():

                raise VideoStorageError(
                    "Unable to open video file"
                )

            success, frame = capture.read()

            if (
                not success
                or frame is None
                or frame.size == 0
            ):

                raise VideoStorageError(
                    "Video does not contain a readable frame"
                )

        finally:

            capture.release()

    # Build Video Metadata

    def _build_video_response(
        self,
        path: Path
    ) -> VideoResponse:

        stat = path.stat()

        match = UPLOADED_FILENAME_PATTERN.fullmatch(
            path.name
        )

        display_name = (
            match.group(1)
            if match
            else path.name
        )

        return VideoResponse(
            filename=path.name,
            display_name=display_name,
            extension=path.suffix.lower(),
            size_bytes=stat.st_size,
            modified_at=datetime.fromtimestamp(
                stat.st_mtime,
                tz=timezone.utc
            ),
            is_uploaded=match is not None
        )

    # List Videos

    def list_videos(self) -> VideoListResponse:

        videos: list[VideoResponse] = []

        for path in self.video_dir.iterdir():

            if (
                path.name.startswith(".")
                or path.is_symlink()
                or not path.is_file()
                or path.suffix.lower()
                not in SUPPORTED_VIDEO_EXTENSIONS
            ):

                continue

            try:

                self._validate_filename(
                    path.name
                )

                videos.append(
                    self._build_video_response(path)
                )

            except (
                VideoStorageError,
                FileNotFoundError
            ):

                continue

        videos.sort(
            key=lambda video: video.modified_at,
            reverse=True
        )

        return VideoListResponse(
            items=videos,
            total=len(videos)
        )

    # Get Video

    def get_video(
        self,
        filename: str
    ) -> VideoResponse:

        path = self._resolve_video_path(
            filename
        )

        return self._build_video_response(
            path
        )

    # Upload Video

    def upload_video(
        self,
        filename: str,
        file: BinaryIO
    ) -> VideoResponse:

        filename = self._validate_filename(
            filename
        )

        if len(filename.encode("utf-8")) > 180:

            raise VideoStorageError(
                "Video filename is too long"
            )

        extension = Path(filename).suffix.lower()

        stored_filename = (
            f"{uuid4()}_{filename}"
        )

        destination = (
            self.video_dir / stored_filename
        )

        temporary_path: Path | None = None

        total_bytes = 0

        try:

            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=".upload-",
                suffix=extension,
                dir=self.video_dir,
                delete=False
            ) as temporary_file:

                temporary_path = Path(
                    temporary_file.name
                )

                while True:

                    chunk = file.read(
                        CHUNK_SIZE
                    )

                    if not chunk:

                        break

                    total_bytes += len(chunk)

                    if (
                        total_bytes
                        > self.max_upload_size
                    ):

                        raise VideoTooLargeError(
                            "Video exceeds maximum upload size"
                        )

                    temporary_file.write(
                        chunk
                    )

            if total_bytes == 0:

                raise VideoStorageError(
                    "Video file is empty"
                )

            self._validate_video(
                temporary_path
            )

            temporary_path.replace(
                destination
            )

            return self._build_video_response(
                destination
            )

        finally:

            if temporary_path is not None:

                temporary_path.unlink(
                    missing_ok=True
                )

    # Delete Uploaded Video

    def delete_video(
        self,
        filename: str
    ) -> str:

        path = self._resolve_video_path(
            filename
        )

        if not UPLOADED_FILENAME_PATTERN.fullmatch(
            path.name
        ):

            raise VideoStorageError(
                "Sample videos cannot be deleted"
            )

        path.unlink()

        return path.name
