
import argparse
import json

from pathlib import Path
from datetime import datetime

import httpx

from app.schemas.recognition_event import (
    RecognitionEvent,
    CameraDirection
)

from app.services.recognition_api_client import (
    RecognitionAPIClient
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "report",
        type=Path
    )

    parser.add_argument(
        "--api-url",
        default="http://127.0.0.1:8000/api/v1"
    )

    args = parser.parse_args()

    with args.report.open(
        encoding="utf-8"
    ) as file:

        report = json.load(file)

    events = report.get(
        "recognition_events",
        []
    )

    print("=" * 60)
    print("Vision - Recognition Event Publisher")
    print("=" * 60)

    print(f"Total events: {len(events)}")

    succeeded = 0
    failed = 0

    with RecognitionAPIClient(
        base_url=args.api_url
    ) as client:

        for item in events:

            try:

                payload = dict(item)

                payload["direction"] = CameraDirection(
                    payload["direction"]
                )

                payload["detected_at"] = (
                    datetime.fromisoformat(
                        payload["detected_at"]
                    )
                )

                event = RecognitionEvent(**payload)

                result = client.publish(event)

                succeeded += 1

                print(
                    f"[{result['action'].upper()}] "
                    f"{event.plate} | "
                    f"{event.province}"
                )

                print(
                    json.dumps(
                        result,
                        ensure_ascii=False,
                        indent=2
                    )
                )

            except (
                httpx.HTTPError,
                ValueError,
                TypeError,
                KeyError
            ) as exc:

                failed += 1

                print(f"[FAILED] {exc}")

    print("=" * 60)
    print(f"Succeeded: {succeeded}")
    print(f"Failed: {failed}")
    print("=" * 60)

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
