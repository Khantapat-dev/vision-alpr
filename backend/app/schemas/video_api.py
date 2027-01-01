
from datetime import datetime

from pydantic import BaseModel, Field


class VideoResponse(BaseModel):

    filename: str

    display_name: str

    extension: str

    size_bytes: int = Field(
        ge=0
    )

    modified_at: datetime

    is_uploaded: bool


class VideoListResponse(BaseModel):

    items: list[VideoResponse]

    total: int = Field(
        ge=0
    )


class VideoUploadResponse(BaseModel):

    message: str

    video: VideoResponse


class VideoDeleteResponse(BaseModel):

    message: str

    filename: str
