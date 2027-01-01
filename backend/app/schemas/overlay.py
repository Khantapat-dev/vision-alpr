
from pydantic import BaseModel, ConfigDict


class OverlayOptions(BaseModel):

    model_config = ConfigDict(
        frozen=True,
        extra="forbid"
    )

    enabled: bool = True

    show_bounding_box: bool = True

    show_track_id: bool = True

    show_confidence: bool = True

    show_status: bool = True

    @property
    def has_visible_elements(self) -> bool:

        return self.enabled and any((
            self.show_bounding_box,
            self.show_track_id,
            self.show_confidence,
            self.show_status
        ))
