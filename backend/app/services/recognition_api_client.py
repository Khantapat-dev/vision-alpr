
from dataclasses import asdict

import httpx

from app.schemas.recognition_event import (
    RecognitionEvent
)


class RecognitionAPIClient:

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000/api/v1",
        timeout: float = 10.0
    ):

        self.client = httpx.Client(
            base_url=base_url.rstrip("/") + "/",
            timeout=timeout
        )


    def publish(
        self,
        event: RecognitionEvent
    ) -> dict:

        payload = asdict(event)

        payload["direction"] = event.direction.value

        payload["detected_at"] = (
            event.detected_at.isoformat()
        )

        response = self.client.post(
            "recognitions",
            json=payload
        )

        response.raise_for_status()

        return response.json()


    def close(self):

        self.client.close()


    def __enter__(self):

        return self


    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback
    ):

        self.close()
