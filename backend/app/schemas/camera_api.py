from datetime import datetime

from pydantic import BaseModel, ConfigDict

from app.schemas.recognition_event import CameraDirection


class CameraResponse(BaseModel):

    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    location: str
    direction: CameraDirection
    is_active: bool
    created_at: datetime