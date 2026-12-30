
import argparse

from pathlib import Path

import cv2

from app.services.plate_tracker import PlateTrackingService
from app.services.paddle_ocr import PaddleOCRService
from app.services.ocr_scheduler import OCRScheduler
from app.schemas.scheduling import OCRSchedulingConfig

from app.pipelines.tracking_recognition_pipeline import (
    TrackingRecognitionPipeline
)

from app.services.recognition_runner import RecognitionRunner
from app.schemas.recognition_runner import RunnerFrame


BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    BASE_DIR
    / "weights"
    / "license-plate-finetune-v1n.pt"
)


def main():

    parser = argparse.ArgumentParser(
        description="Vision - Live Recognition Preview"
    )

    parser.add_argument("video", type=Path)

    parser.add_argument(
        "--frame-interval",
        type=int,
        default=5
    )

    args = parser.parse_args()

    video_path = args.video.expanduser().resolve()

    if not video_path.is_file():
        raise FileNotFoundError(video_path)

    print("Initializing Vision Recognition Engine...")

    # 1. Initialize AI services

    tracker = PlateTrackingService(
        model_path=MODEL_PATH
    )

    ocr = PaddleOCRService(device="cpu")

    scheduler = OCRScheduler(
        config=OCRSchedulingConfig(
            frame_interval=args.frame_interval
        )
    )

    pipeline = TrackingRecognitionPipeline(
        tracker=tracker,
        ocr=ocr,
        scheduler=scheduler
    )

    # 2. Initialize runner

    runner = RecognitionRunner(
        pipeline=pipeline
    )

    window_name = "Vision - Live Recognition"

    confirmed_tracks = set()

    # 3. Handle each processed frame

    def on_frame(output: RunnerFrame):

        image = output.annotated_frame

        result = output.recognition

        # Display performance information

        lines = [
            f"FPS: {output.fps:.1f}",
            f"Frame: {output.frame_number}",
            f"Tracked plates: {result.total}",
            f"Processing: {output.processing_ms:.1f} ms"
        ]

        cv2.rectangle(
            image,
            (10, 10),
            (260, 115),
            (20, 20, 20),
            -1
        )

        for index, line in enumerate(lines):

            cv2.putText(
                image,
                line,
                (20, 32 + index * 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

        # Print confirmed license plates

        for observation in result.confirmed:

            if observation.track_id in confirmed_tracks:
                continue

            confirmed_tracks.add(
                observation.track_id
            )

            consensus = observation.consensus

            print(
                f"[CONFIRMED] "
                f"Track {observation.track_id} | "
                f"{consensus.plate} | "
                f"{consensus.province}"
            )

        # Show annotated video

        cv2.imshow(
            window_name,
            image
        )

        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), 27):

            runner.stop()

    # 4. Start recognition

    try:

        cv2.namedWindow(
            window_name,
            cv2.WINDOW_NORMAL
        )

        cv2.resizeWindow(
            window_name,
            960,
            540
        )

        print("Recognition started")
        print(f"Tracking device: {tracker.device}")
        print(f"OCR device: {ocr.device}")
        print("Press Q or ESC to stop")

        runner.run(
            source=video_path,
            on_frame=on_frame
        )

    finally:

        cv2.destroyAllWindows()

    # 5. Print summary

    print("=" * 60)
    print("Vision Recognition Preview Summary")
    print("=" * 60)

    print(f"Status: {runner.status.value}")
    print(f"Processed frames: {runner.processed_frames}")
    print(f"Source FPS: {runner.source_fps:.2f}")
    print(f"Actual FPS: {runner.actual_fps:.2f}")
    print(f"Elapsed: {runner.elapsed_seconds:.2f} seconds")
    print(f"Confirmed tracks: {len(confirmed_tracks)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
