
from pathlib import Path
from time import perf_counter, sleep

import cv2
import numpy as np

from app.core.config import settings

from app.schemas.recognition_control import (
    RecognitionStartRequest,
    RecognitionStatus
)

from app.services.recognition_manager import (
    RecognitionManager
)


TERMINAL_STATUSES = {
    RecognitionStatus.STOPPED,
    RecognitionStatus.COMPLETED,
    RecognitionStatus.FAILED
}


def main():

    manager = RecognitionManager()

    observed_sequences = set()

    last_sequence = 0

    start_time = perf_counter()

    try:

        print("=== Streaming Integration Test ===")

        response = manager.start(
            RecognitionStartRequest(
                source_type="video",
                source="car.mp4",
                direction="entry",
                frame_interval=5,
                publish=False
            )
        )

        session_id = response.session.session_id

        print("Session ID:", session_id)

        print("Publish mode:", response.session.publish)

        print(
            "Maximum streaming FPS:",
            settings.streaming_max_fps
        )

        print("\nWaiting for streaming frames...\n")

        while True:

            if perf_counter() - start_time > 120:

                raise TimeoutError(
                    "Recognition session timed out"
                )

            status = manager.get_status()

            snapshot = manager.get_stream_snapshot()

            assert snapshot.session_id == session_id

            frame = snapshot.frame

            if (
                frame is not None
                and frame.sequence != last_sequence
            ):

                assert frame.session_id == session_id

                assert frame.sequence > last_sequence

                observed_sequences.add(
                    frame.sequence
                )

                last_sequence = frame.sequence

                print(
                    f"Sequence: {frame.sequence:03d} | "
                    f"Frame: {frame.frame_number:03d} | "
                    f"Size: {frame.width}x{frame.height} | "
                    f"JPEG: "
                    f"{len(frame.jpeg_bytes) / 1024:.2f} KiB"
                )

            if status.status in TERMINAL_STATUSES:

                break

            sleep(
                settings.streaming_poll_interval
            )

        final_status = manager.get_status()

        final_snapshot = manager.get_stream_snapshot()

        final_frame = final_snapshot.frame

        print("\n=== Recognition Results ===")

        print("Status:", final_status.status.value)

        print(
            "Processed frames:",
            final_status.metrics.processed_frames
        )

        print(
            "Source FPS:",
            round(
                final_status.metrics.source_fps,
                2
            )
        )

        print(
            "Actual FPS:",
            round(
                final_status.metrics.actual_fps,
                2
            )
        )

        print(
            "Elapsed seconds:",
            round(
                final_status.metrics.elapsed_seconds,
                2
            )
        )

        print(
            "Confirmed tracks:",
            final_status.metrics.confirmed_tracks
        )

        print(
            "Published events:",
            final_status.metrics.published_events
        )

        print("\n=== Streaming Results ===")

        print("Buffer active:", final_snapshot.active)

        print(
            "Observed sequences:",
            len(observed_sequences)
        )

        if final_status.status == RecognitionStatus.FAILED:

            raise RuntimeError(
                final_status.error
                or "Recognition failed"
            )

        assert (
            final_status.status
            == RecognitionStatus.COMPLETED
        )

        assert final_snapshot.active is False

        assert final_frame is not None

        assert final_frame.session_id == session_id

        assert final_status.metrics.published_events == 0

        assert (
            final_frame.frame_number
            <= final_status.metrics.processed_frames
        )

        assert (
            final_frame.width
            <= settings.streaming_max_width
        )

        print(
            "Total encoded frames:",
            final_frame.sequence
        )

        print(
            "Last encoded frame:",
            final_frame.frame_number
        )

        elapsed = final_status.metrics.elapsed_seconds

        if elapsed > 0:

            print(
                "Average streaming FPS:",
                round(
                    final_frame.sequence / elapsed,
                    2
                )
            )

        # Verify that JPEG data is decodable.

        decoded = cv2.imdecode(
            np.frombuffer(
                final_frame.jpeg_bytes,
                dtype=np.uint8
            ),
            cv2.IMREAD_COLOR
        )

        assert decoded is not None

        assert decoded.shape[:2] == (
            final_frame.height,
            final_frame.width
        )

        # Save the latest preview for inspection.

        output_dir = (
            Path(__file__).resolve().parents[2]
            / "samples"
            / "streaming"
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        output_path = (
            output_dir
            / "latest_frame.jpg"
        )

        output_path.write_bytes(
            final_frame.jpeg_bytes
        )

        print("JPEG decoding: PASSED")

        print("Saved preview:", output_path)

        print("\nStreaming integration: PASSED")

    finally:

        shutdown_success = manager.shutdown()

        if not shutdown_success:

            raise RuntimeError(
                "Recognition manager shutdown timed out"
            )

        snapshot = manager.get_stream_snapshot()

        assert snapshot.frame is None

        assert snapshot.session_id is None

        assert snapshot.active is False

        print("Frame buffer cleanup: PASSED")


if __name__ == "__main__":

    main()
