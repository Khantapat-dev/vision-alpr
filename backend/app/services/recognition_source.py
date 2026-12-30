
from pathlib import Path

from app.core.config import settings

from app.schemas.recognition_control import (
    RecognitionSourceType,
    RecognitionStartRequest
)


SUPPORTED_VIDEO_EXTENSIONS = {
    ".mp4",
    ".avi",
    ".mov",
    ".mkv"
}


class RecognitionSourceError(ValueError):

    pass


def resolve_recognition_source(
    request: RecognitionStartRequest
) -> Path:

    # 1. Validate source type

    if request.source_type != RecognitionSourceType.VIDEO:

        raise RecognitionSourceError(
            "Only video sources are currently supported"
        )

    # 2. Validate filename

    source = request.source.strip()

    if (
        not source
        or source in (".", "..")
        or "/" in source
        or "\\" in source
        or "\x00" in source
        or Path(source).is_absolute()
    ):

        raise RecognitionSourceError(
            "Source must be a valid video filename"
        )

    # 3. Validate file extension

    extension = Path(source).suffix.lower()

    if extension not in SUPPORTED_VIDEO_EXTENSIONS:

        raise RecognitionSourceError(
            f"Unsupported video extension: {extension}"
        )

    # 4. Resolve absolute path

    video_dir = (
        settings.recognition_video_dir
        .expanduser()
        .resolve()
    )

    video_path = (
        video_dir / source
    ).resolve()

    # 5. Prevent path traversal

    if not video_path.is_relative_to(video_dir):

        raise RecognitionSourceError(
            "Video source is outside the allowed directory"
        )

    # 6. Validate file existence

    if not video_path.is_file():

        raise RecognitionSourceError(
            f"Video source not found: {source}"
        )

    return video_path
