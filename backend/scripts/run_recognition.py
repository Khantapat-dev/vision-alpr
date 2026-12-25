
import argparse
import json

from pathlib import Path
from datetime import datetime
from collections import Counter
from statistics import mean
from time import perf_counter
from dataclasses import asdict

import cv2

import httpx

from app.services.recognition_api_client import (
    RecognitionAPIClient
)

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

from app.pipelines.tracking_recognition_pipeline import (
    TrackingRecognitionPipeline
)

from app.schemas.recognition_event import (
    CameraConfig,
    CameraDirection
)

from app.services.recognition_event_service import (
    RecognitionEventService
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
    / "tracking_recognition_pipeline"
)


def main():

    parser = argparse.ArgumentParser(
        description="Vision - Tracking Recognition Pipeline"
    )

    parser.add_argument("video", type=Path)

    parser.add_argument(
        "--frame-interval",
        type=int,
        default=5
    )

    parser.add_argument(
    "--api-url",
    default="http://127.0.0.1:8000/api/v1"
)

    parser.add_argument(
        "--direction",
        choices=["entry", "exit"],
        default="entry"
    )

    parser.add_argument(
        "--publish",
        action="store_true"
    )

    args = parser.parse_args()

    video_path = args.video.expanduser().resolve()

    if not video_path.is_file():
        raise FileNotFoundError(video_path)

    config = OCRSchedulingConfig(
        frame_interval=args.frame_interval
    )

    print("=" * 75)
    print("Vision - Tracking Recognition Pipeline")
    print("=" * 75)

    initialization_start = perf_counter()

    tracker = PlateTrackingService(
        model_path=MODEL_PATH
    )

    ocr = PaddleOCRService(device="cpu")

    scheduler = OCRScheduler(config=config)

    pipeline = TrackingRecognitionPipeline(
        tracker=tracker,
        ocr=ocr,
        scheduler=scheduler
    )

    # Initialize Recognition Event Service

    direction = CameraDirection(args.direction)

    event_service = RecognitionEventService(
        camera=CameraConfig(
            camera_id=f"camera-{direction.value}-01",
            location="Main Gate",
            direction=direction
        ),
        cooldown_seconds=30
    )

    api_client = (
        RecognitionAPIClient(
            base_url=args.api_url
        )
        if args.publish
        else None
    )

    published_events = 0
    failed_events = 0

    recognition_events = []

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

    print(f"Camera: {event_service.camera.camera_id}")
    print(f"Location: {event_service.camera.location}")

    print(
        f"Direction: "
        f"{event_service.camera.direction.value}"
    )

    print(
        f"Cooldown: "
        f"{event_service.cooldown_seconds} seconds"
    )

    frame_times = []
    tracking_times = []
    ocr_times = []
    validation_times = []

    total_observations = 0
    ocr_calls = 0

    statuses = Counter()
    skip_reasons = Counter()

    unique_plate_keys = set()

    records = []

    stop_reason = "end_of_video"

    run_start = perf_counter()

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            result = pipeline.process(frame)

            frame_times.append(result.total_ms)

            tracking_times.append(
                result.tracking_ms
            )

            ocr_times.append(result.ocr_ms)

            validation_times.append(
                result.validation_ms
            )

            total_observations += result.total

            ocr_calls += len(result.recognized)

            # Collect OCR observations

            for item in result.observations:

                if not item.ocr_executed:

                    skip_reasons[
                        item.decision.reason.value
                    ] += 1

                    continue

                recognition = item.recognition

                status = recognition.status.value

                statuses[status] += 1

                if recognition.plate_key:

                    unique_plate_keys.add(
                        recognition.plate_key
                    )

                records.append({
                    "frame": item.frame_number,
                    "track_id": item.track_id,
                    "plate": recognition.plate,
                    "province": recognition.province,
                    "plate_key": recognition.plate_key,
                    "plate_valid": recognition.plate_valid,
                    "plate_confidence": (
                        recognition.plate_confidence
                    ),
                    "province_confidence": (
                        recognition.province_confidence
                    ),
                    "detection_confidence": (
                        item.track.confidence
                    ),
                    "sharpness": item.track.sharpness,
                    "status": status,
                    "reason": recognition.reason,
                    "processing_ms": item.processing_ms,
                    "consensus_status": (
                        item.consensus.status.value
                        if item.consensus is not None
                        else None
                    ),
                    "consensus_plate_key": (
                        item.consensus.plate_key
                        if item.consensus is not None
                        else None
                    )
                })

                print(
                    f"Frame {item.frame_number:04d} | "
                    f"Track {item.track_id:02d} | "
                    f"{recognition.plate or 'UNKNOWN'} | "
                    f"{recognition.province or 'UNKNOWN'} | "
                    f"{status.upper()}"
                )

            # Generate recognition events
            # Only confirmed consensus can create events

            for observation in result.confirmed:

                if observation.consensus is None:
                    continue

                event = event_service.process(
                    consensus=observation.consensus,
                    frame_number=result.frame_number
                )

                if event is None:
                    continue

                recognition_events.append(event)


                if api_client is not None:

                    try:

                        response = api_client.publish(event)

                        published_events += 1

                        print(
                            f"[API] "
                            f"{response['action'].upper()} | "
                            f"{event.plate} | "
                            f"{event.direction.value}"
                        )

                        if response["parking_fee"] is not None:

                            print(
                                f"[FEE] "
                                f"{response['parking_fee']} THB"
                            )

                    except httpx.HTTPError as exc:

                        failed_events += 1

                        print(
                            f"[API ERROR] {exc}"
                        )


                print(
                    f"[EVENT] "
                    f"Frame {event.frame_number:04d} | "
                    f"Track {event.track_id:02d} | "
                    f"{event.plate} | "
                    f"{event.province} | "
                    f"{event.direction.value.upper()}"
                )

    except KeyboardInterrupt:

        stop_reason = "keyboard_interrupt"

    finally:

        cap.release()
        if api_client is not None:
            api_client.close()

    elapsed_seconds = (
        perf_counter() - run_start
    )

    def average(values):

        return mean(values) if values else 0.0

    processed_frames = len(frame_times)

    actual_fps = (
        processed_frames / elapsed_seconds
        if elapsed_seconds > 0
        else 0.0
    )

    skipped_ocr = sum(skip_reasons.values())

    ocr_reduction = (
        skipped_ocr / total_observations
        if total_observations > 0
        else 0.0
    )

    # Collect final consensus results

    consensus_results = (
        pipeline.consensus.get_results()
    )

    consensus_statuses = Counter(
        result.status.value
        for result in consensus_results
    )

    confirmed_plate_keys = sorted({
        result.plate_key
        for result in consensus_results
        if result.plate_key is not None
    })

    # Generate summary

    summary = {
        "processed_frames": processed_frames,
        "unique_track_ids": len(scheduler.states),
        "total_observations": total_observations,
        "ocr_calls": ocr_calls,
        "skipped_ocr": skipped_ocr,
        "ocr_reduction": ocr_reduction,
        "accepted": statuses["accepted"],
        "retry": statuses["retry"],
        "rejected": statuses["rejected"],
        "unique_plate_keys": sorted(unique_plate_keys),
        "consensus_pending": (
            consensus_statuses["pending"]
        ),
        "consensus_partial": (
            consensus_statuses["partial"]
        ),
        "consensus_confirmed": (
            consensus_statuses["confirmed"]
        ),
        "confirmed_plate_keys": confirmed_plate_keys,
        "total_events": len(recognition_events),
        "average_tracking_ms": average(tracking_times),
        "average_ocr_per_frame_ms": average(ocr_times),
        "average_ocr_per_call_ms": (
            sum(ocr_times) / ocr_calls
            if ocr_calls > 0 else 0.0
        ),
        "average_validation_ms": average(validation_times),
        "average_pipeline_ms": average(frame_times),
        "actual_fps": actual_fps,
        "elapsed_seconds": elapsed_seconds,
        "stop_reason": stop_reason
    }

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_dir = (
        OUTPUT_DIR
        / f"{video_path.stem}_{timestamp}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Serialize consensus results

    consensus_records = []

    for result in consensus_results:

        consensus_records.append({
            "track_id": result.track_id,
            "status": result.status.value,
            "plate": result.plate,
            "province": result.province,
            "plate_key": result.plate_key,
            "total_observations": (
                result.total_observations
            ),
            "plate_candidate": (
                asdict(result.plate_candidate)
                if result.plate_candidate is not None
                else None
            ),
            "province_candidate": (
                asdict(result.province_candidate)
                if result.province_candidate is not None
                else None
            ),
            "reason": result.reason
        })

    # Serialize recognition events

    event_records = []

    for event in recognition_events:

        event_data = asdict(event)

        event_data["direction"] = (
            event.direction.value
        )

        event_data["detected_at"] = (
            event.detected_at.isoformat()
        )

        event_records.append(event_data)

    # Generate JSON report

    report = {
        "video": video_path.name,
        "source_fps": source_fps,
        "configuration": asdict(config),
        "consensus_configuration": asdict(
            pipeline.consensus.config
        ),
        "camera": {
            "camera_id": event_service.camera.camera_id,
            "location": event_service.camera.location,
            "direction": (
                event_service.camera.direction.value
            ),
            "cooldown_seconds": (
                event_service.cooldown_seconds
            )
        },
        "summary": summary,
        "skip_reasons": dict(skip_reasons),
        "tracks": [
            asdict(state)
            for state in scheduler.states.values()
        ],
        "observations": records,
        "consensus_results": consensus_records,
        "recognition_events": event_records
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

    # Print pipeline summary

    print("=" * 75)
    print("Tracking Recognition Pipeline Summary")
    print("=" * 75)

    for key, value in summary.items():

        if isinstance(value, float):

            if key == "ocr_reduction":

                print(f"{key}: {value:.2%}")

            else:

                print(f"{key}: {value:.4f}")

        else:

            print(f"{key}: {value}")

    # Print OCR states

    print("=" * 75)
    print("Track OCR States")
    print("=" * 75)

    for track_id, state in sorted(
        scheduler.states.items()
    ):

        print(
            f"Track {track_id:02d} | "
            f"Attempts: {state.attempts} | "
            f"Accepted: {state.accepted} | "
            f"Retry: {state.retry} | "
            f"Rejected: {state.rejected}"
        )

    # Print consensus results

    print("=" * 75)
    print("Final Consensus Results")
    print("=" * 75)

    for result in consensus_results:

        print("-" * 75)

        print(f"Track ID: {result.track_id}")

        print(
            f"Status: {result.status.value.upper()}"
        )

        print(f"Plate: {result.plate or 'UNKNOWN'}")

        print(
            f"Province: {result.province or 'UNKNOWN'}"
        )

        if result.plate_candidate:

            candidate = result.plate_candidate

            print(
                f"Plate votes: "
                f"{candidate.votes}/{candidate.total_votes}"
            )

            print(
                f"Plate ratio: {candidate.ratio:.2%}"
            )

        if result.province_candidate:

            candidate = result.province_candidate

            print(
                f"Province votes: "
                f"{candidate.votes}/{candidate.total_votes}"
            )

            print(
                f"Province ratio: {candidate.ratio:.2%}"
            )

        print(f"Plate key: {result.plate_key}")

        print(f"Reason: {result.reason}")

    # Print recognition events

    print("=" * 75)
    print("Recognition Events")
    print("=" * 75)

    print(
        f"Total events: {len(recognition_events)}"
    )

    for event in recognition_events:

        print("-" * 75)

        print(f"Event ID: {event.event_id}")
        print(f"Camera: {event.camera_id}")
        print(f"Location: {event.location}")
        print(f"Direction: {event.direction.value}")
        print(f"Track ID: {event.track_id}")
        print(f"Frame: {event.frame_number}")
        print(f"Plate: {event.plate}")
        print(f"Province: {event.province}")
        print(f"Plate key: {event.plate_key}")
        print(f"Plate votes: {event.plate_votes}")
        print(f"Province votes: {event.province_votes}")

        print(
            f"Detected at: "
            f"{event.detected_at.isoformat()}"
        )

    # Finish

    print("=" * 75)
    print(f"Report: {report_path}")
    print("Tracking recognition completed!")
    print(f"Published events: {published_events}")
    print(f"Failed events: {failed_events}")
    print("=" * 75)


if __name__ == "__main__":
    main()
