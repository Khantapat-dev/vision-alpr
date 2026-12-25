
import argparse
import json

from pathlib import Path
from datetime import datetime
from collections import Counter
from dataclasses import asdict
from statistics import mean
from time import perf_counter

import cv2

from app.services.plate_tracker import (
    PlateTrackingService
)

from app.services.paddle_ocr import (
    PaddleOCRService
)

from app.services.ocr_scheduler import (
    OCRScheduler
)

from app.schemas.scheduling import (
    OCRSchedulingConfig
)

from app.core.recognition_validation import (
    RecognitionInput,
    validate_recognition
)


BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    BASE_DIR
    / "weights"
    / "license-plate-finetune-v1n.pt"
)

OUTPUT_DIR = (
    BASE_DIR
    / "samples"
    / "output"
    / "ocr_scheduling"
)


def main():

    parser = argparse.ArgumentParser(
        description="Vision - OCR Scheduling"
    )

    parser.add_argument(
        "video",
        type=Path
    )

    parser.add_argument(
        "--frame-interval",
        type=int,
        default=5
    )

    args = parser.parse_args()

    video_path = args.video.expanduser().resolve()

    if not video_path.is_file():
        raise FileNotFoundError(video_path)

    config = OCRSchedulingConfig(
        frame_interval=args.frame_interval
    )

    print("=" * 75)
    print("Vision - OCR Scheduling")
    print("=" * 75)

    initialization_start = perf_counter()

    tracker = PlateTrackingService(
        model_path=MODEL_PATH
    )

    ocr = PaddleOCRService(
        device="cpu"
    )

    scheduler = OCRScheduler(
        config=config
    )

    initialization_ms = (
        perf_counter() - initialization_start
    ) * 1000

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():

        cap.release()

        raise RuntimeError(
            f"Unable to open video: {video_path}"
        )

    source_fps = cap.get(cv2.CAP_PROP_FPS)

    print(f"Video: {video_path.name}")
    print(f"Tracking device: {tracker.device}")
    print(f"OCR device: {ocr.device}")
    print(f"Source FPS: {source_fps:.2f}")
    print(f"Frame interval: {config.frame_interval}")
    print(f"Initialization: {initialization_ms:.2f} ms")
    print("=" * 75)

    frame_number = 0
    total_observations = 0
    ocr_calls = 0

    tracking_times = []
    ocr_times = []
    frame_times = []

    skip_reasons = Counter()
    recognition_statuses = Counter()

    track_predictions = {}

    records = []

    stop_reason = "end_of_video"

    run_start = perf_counter()

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            frame_start = perf_counter()

            frame_number += 1

            tracking_result = tracker.track(frame)

            tracking_times.append(
                tracking_result.processing_ms
            )

            total_observations += tracking_result.total

            for track in tracking_result.tracks:

                decision = scheduler.evaluate(
                    track=track,
                    frame_number=frame_number
                )

                if not decision.should_recognize:

                    skip_reasons[
                        decision.reason.value
                    ] += 1

                    continue

                scheduler.record_attempt(
                    track_id=track.track_id,
                    frame_number=frame_number
                )

                ocr_calls += 1

                ocr_result = ocr.recognize(
                    track.crop
                )

                ocr_times.append(
                    ocr_result.processing_ms
                )

                recognition = validate_recognition(
                    RecognitionInput(
                        raw_plate=ocr_result.plate,
                        raw_province=ocr_result.province,
                        plate_confidence=(
                            ocr_result.plate_confidence
                        ),
                        province_confidence=(
                            ocr_result.province_confidence
                        )
                    )
                )

                scheduler.record_result(
                    track_id=track.track_id,
                    status=recognition.status
                )

                status = recognition.status.value

                recognition_statuses[status] += 1

                if track.track_id not in track_predictions:

                    track_predictions[track.track_id] = (
                        Counter()
                    )

                if recognition.plate_key:

                    track_predictions[
                        track.track_id
                    ][recognition.plate_key] += 1

                records.append({
                    "frame": frame_number,
                    "track_id": track.track_id,
                    "detection_confidence": track.confidence,
                    "sharpness": track.sharpness,
                    "crop_width": track.detection.width,
                    "crop_height": track.detection.height,
                    "plate": recognition.plate,
                    "province": recognition.province,
                    "plate_key": recognition.plate_key,
                    "plate_confidence": (
                        recognition.plate_confidence
                    ),
                    "province_confidence": (
                        recognition.province_confidence
                    ),
                    "status": status,
                    "reason": recognition.reason,
                    "ocr_ms": ocr_result.processing_ms
                })

                print(
                    f"Frame {frame_number:04d} | "
                    f"Track {track.track_id:02d} | "
                    f"{recognition.plate or 'UNKNOWN'} | "
                    f"{recognition.province or 'UNKNOWN'} | "
                    f"{status.upper()} | "
                    f"OCR: {ocr_result.processing_ms:.2f} ms"
                )

            frame_times.append(
                (perf_counter() - frame_start) * 1000
            )

    except KeyboardInterrupt:

        stop_reason = "keyboard_interrupt"

    finally:

        cap.release()

    elapsed_seconds = perf_counter() - run_start

    def average(values):

        return mean(values) if values else 0.0

    actual_fps = (
        len(frame_times) / elapsed_seconds
        if elapsed_seconds > 0
        else 0.0
    )

    ocr_reduction = (
        1 - ocr_calls / total_observations
        if total_observations > 0
        else 0.0
    )

    unique_plate_keys = sorted({
        plate_key
        for predictions in track_predictions.values()
        for plate_key in predictions
    })

    track_summaries = []

    print("=" * 75)
    print("Track OCR Summary")
    print("=" * 75)

    for track_id, state in sorted(
        scheduler.states.items()
    ):

        predictions = dict(
            track_predictions.get(track_id, {})
        )

        track_summary = {
            **asdict(state),
            "accepted_predictions": predictions
        }

        track_summaries.append(track_summary)

        print("-" * 75)
        print(f"Track ID: {track_id}")
        print(f"OCR attempts: {state.attempts}")
        print(f"Accepted: {state.accepted}")
        print(f"Retry: {state.retry}")
        print(f"Rejected: {state.rejected}")

        print("Accepted predictions:")

        for plate_key, count in predictions.items():

            print(f"  {plate_key}: {count}")

    print("=" * 75)
    print("Scheduling Skip Reasons")
    print("=" * 75)

    for reason, count in skip_reasons.most_common():

        print(f"{reason}: {count}")

    summary = {
        "processed_frames": len(frame_times),
        "unique_track_ids": len(scheduler.states),
        "total_observations": total_observations,
        "ocr_calls": ocr_calls,
        "skipped_ocr": sum(skip_reasons.values()),
        "ocr_reduction": ocr_reduction,
        "accepted": recognition_statuses["accepted"],
        "retry": recognition_statuses["retry"],
        "rejected": recognition_statuses["rejected"],
        "unique_plate_keys": unique_plate_keys,
        "average_tracking_ms": average(tracking_times),
        "average_ocr_ms": average(ocr_times),
        "average_frame_ms": average(frame_times),
        "actual_fps": actual_fps,
        "elapsed_seconds": elapsed_seconds,
        "stop_reason": stop_reason
    }

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_dir = (
        OUTPUT_DIR
        / f"{video_path.stem}_interval{config.frame_interval}_{timestamp}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    report = {
        "video": video_path.name,
        "source_fps": source_fps,
        "initialization_ms": initialization_ms,
        "configuration": asdict(config),
        "summary": summary,
        "skip_reasons": dict(skip_reasons),
        "tracks": track_summaries,
        "observations": records
    }

    report_path = output_dir / "result.json"

    report_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )

    print("=" * 75)
    print("OCR Scheduling Summary")
    print("=" * 75)

    print(f"Processed frames: {len(frame_times)}")
    print(f"Unique track IDs: {len(scheduler.states)}")
    print(f"Total observations: {total_observations}")
    print(f"OCR calls: {ocr_calls}")
    print(f"Skipped OCR: {sum(skip_reasons.values())}")
    print(f"OCR reduction: {ocr_reduction:.2%}")

    print("-" * 75)

    print(f"Accepted: {recognition_statuses['accepted']}")
    print(f"Retry: {recognition_statuses['retry']}")
    print(f"Rejected: {recognition_statuses['rejected']}")

    print(f"Unique accepted plates: {len(unique_plate_keys)}")

    for plate_key in unique_plate_keys:

        print(f"  - {plate_key}")

    print("-" * 75)

    print(
        f"Average tracking: "
        f"{average(tracking_times):.2f} ms"
    )

    print(
        f"Average OCR per call: "
        f"{average(ocr_times):.2f} ms"
    )

    print(
        f"Average frame processing: "
        f"{average(frame_times):.2f} ms"
    )

    print(f"Source FPS: {source_fps:.2f}")
    print(f"Actual FPS: {actual_fps:.2f}")
    print(f"Elapsed: {elapsed_seconds:.2f}s")
    print(f"Stop reason: {stop_reason}")

    print("=" * 75)
    print(f"Report: {report_path}")
    print("OCR scheduling completed!")
    print("=" * 75)


if __name__ == "__main__":
    main()
