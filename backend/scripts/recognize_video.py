
import argparse
import json

from pathlib import Path
from datetime import datetime
from statistics import mean
from time import perf_counter

import cv2

from app.services.plate_detector import (
    LicensePlateDetector
)

from app.services.paddle_ocr import (
    PaddleOCRService
)

from app.pipelines.recognition_pipeline import (
    RecognitionPipeline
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
    / "video_recognition"
)

STATUS_COLORS = {
    "accepted": (0, 255, 0),
    "retry": (0, 165, 255),
    "rejected": (0, 0, 255)
}


def parse_arguments():

    parser = argparse.ArgumentParser(
        description="Vision - Video Recognition"
    )

    parser.add_argument(
        "video",
        type=Path
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "mps"],
        default=None
    )

    parser.add_argument(
        "--max-frames",
        type=int,
        default=30
    )

    parser.add_argument(
        "--no-preview",
        action="store_true"
    )

    parser.add_argument(
        "--frame-stride",
        type=int,
        default=1,
        help="Process every Nth source frame"
    )

    args = parser.parse_args()

    if args.frame_stride < 1:
        parser.error(
            "frame-stride must be at least 1"
        )

    if args.max_frames < 0:
        parser.error(
            "max-frames must be at least 0"
        )

    return args


def draw_overlay(
    frame,
    frame_number,
    source_fps,
    processing_fps,
    result
):

    for index, item in enumerate(
        result.plates,
        start=1
    ):

        bbox = item.detection.bbox

        status = item.recognition.status.value

        color = STATUS_COLORS[status]

        cv2.rectangle(
            frame,
            (bbox.x1, bbox.y1),
            (bbox.x2, bbox.y2),
            color,
            2
        )

        label = (
            f"#{index} {status.upper()}"
        )

        cv2.putText(
            frame,
            label,
            (bbox.x1, max(20, bbox.y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

    lines = [
        f"Frame: {frame_number}",
        f"Source FPS: {source_fps:.2f}",
        f"Pipeline FPS: {processing_fps:.2f}",
        f"Latency: {result.total_ms:.2f} ms",
        f"Detected: {result.total}",
        f"Accepted: {len(result.accepted)}"
    ]

    cv2.rectangle(
        frame,
        (0, 0),
        (330, 175),
        (0, 0, 0),
        -1
    )

    for index, line in enumerate(lines):

        cv2.putText(
            frame,
            line,
            (10, 25 + index * 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

    return frame


def main():

    args = parse_arguments()

    video_path = args.video.expanduser().resolve()

    if not video_path.is_file():
        raise FileNotFoundError(video_path)

    print("=" * 75)
    print("Vision - Video Recognition Baseline")
    print("=" * 75)

    # Initialize AI services only once

    initialization_start = perf_counter()

    detector = LicensePlateDetector(
        model_path=MODEL_PATH,
        device=args.device
    )

    ocr = PaddleOCRService(
        device="cpu"
    )

    pipeline = RecognitionPipeline(
        detector=detector,
        ocr=ocr
    )

    initialization_ms = (
        perf_counter() - initialization_start
    ) * 1000

    # Open video

    cap = cv2.VideoCapture(
        str(video_path)
    )

    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            f"Unable to open video: {video_path}"
        )

    source_fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    print(f"Video: {video_path.name}")
    print(f"Resolution: {width}x{height}")
    print(f"Source FPS: {source_fps:.2f}")
    print(f"Total frames: {total_frames}")
    print(f"Detection device: {detector.device}")
    print(f"OCR device: {ocr.device}")

    print(
        f"Initialization: "
        f"{initialization_ms:.2f} ms"
    )

    print(
        f"Max frames: "
        f"{args.max_frames or 'Unlimited'}"
    )

    print("=" * 75)

    frame_number = 0

    processed_frames = 0
    skipped_frames = 0

    unique_plate_keys = set()

    detected_count = 0
    accepted_count = 0
    retry_count = 0
    rejected_count = 0

    detection_times = []
    ocr_times = []
    validation_times = []
    pipeline_times = []

    records = []

    stop_reason = "end_of_video"

    run_start = perf_counter()

    try:

        while True:

            if (
                args.max_frames > 0
                and frame_number >= args.max_frames
            ):
                stop_reason = "max_frames"
                break

            success, frame = cap.read()

            if not success:
                break

            frame_number += 1

            # Frame sampling
            if (frame_number - 1) % args.frame_stride != 0:

                skipped_frames += 1

                if not args.no_preview:

                    cv2.imshow(
                        "Vision - Video Recognition",
                        frame
                    )

                    key = cv2.waitKey(1) & 0xFF

                    if key == ord("q"):
                        stop_reason = "user_quit"
                        break

                continue

            # Execute recognition pipeline
            result = pipeline.process(frame)

            processed_frames += 1

            for item in result.accepted:

                plate_key = item.recognition.plate_key

                if plate_key:
                    unique_plate_keys.add(plate_key)

            detection_times.append(
                result.detection_ms
            )

            ocr_times.append(
                result.ocr_ms
            )

            validation_times.append(
                result.validation_ms
            )

            pipeline_times.append(
                result.total_ms
            )

            detected_count += result.total

            accepted_count += len(
                result.accepted
            )

            retry_count += len(
                result.retry
            )

            rejected_count += len(
                result.rejected
            )

            processing_fps = (
                1000 / mean(pipeline_times)
            )

            video_timestamp_ms = cap.get(
                cv2.CAP_PROP_POS_MSEC
            )

            frame_records = []

            for item in result.plates:

                recognition = item.recognition

                frame_records.append({
                    "plate": recognition.plate,
                    "province": recognition.province,
                    "plate_key": recognition.plate_key,
                    "status": recognition.status.value,
                    "reason": recognition.reason,
                    "detection_confidence":
                        item.detection.confidence,
                    "plate_confidence":
                        recognition.plate_confidence,
                    "province_confidence":
                        recognition.province_confidence
                })

                print(
                    f"Frame {frame_number:04d} | "
                    f"{recognition.plate or 'UNKNOWN'} | "
                    f"{recognition.province or 'UNKNOWN'} | "
                    f"{recognition.status.value.upper()}"
                )

            records.append({
                "frame": frame_number,
                "video_timestamp_ms": video_timestamp_ms,
                "detected": result.total,
                "accepted": len(result.accepted),
                "retry": len(result.retry),
                "rejected": len(result.rejected),
                "detection_ms": result.detection_ms,
                "ocr_ms": result.ocr_ms,
                "validation_ms": result.validation_ms,
                "total_ms": result.total_ms,
                "plates": frame_records
            })

            print(
                f"Frame {frame_number:04d} | "
                f"Detected: {result.total} | "
                f"Latency: {result.total_ms:.2f} ms | "
                f"FPS: {processing_fps:.2f}"
            )

            # Display video preview

            if not args.no_preview:

                preview = draw_overlay(
                    frame.copy(),
                    frame_number,
                    source_fps,
                    processing_fps,
                    result
                )

                cv2.imshow(
                    "Vision - Video Recognition",
                    preview
                )

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    stop_reason = "user_quit"
                    break

    except KeyboardInterrupt:

        stop_reason = "keyboard_interrupt"

    finally:

        cap.release()

        if not args.no_preview:
            cv2.destroyAllWindows()

    elapsed_seconds = (
        perf_counter() - run_start
    )

    def average(values):
        return mean(values) if values else 0.0

    average_pipeline_ms = average(
        pipeline_times
    )

    pipeline_fps = (
        1000 / average_pipeline_ms
        if average_pipeline_ms > 0
        else 0.0
    )

    actual_fps = (
        processed_frames / elapsed_seconds
        if elapsed_seconds > 0
        else 0.0
    )

    source_throughput_fps = (
        frame_number / elapsed_seconds
        if elapsed_seconds > 0
        else 0.0
    )

    sampling_rate = (
        processed_frames / frame_number
        if frame_number > 0
        else 0.0
    )

    # Prepare summary

    summary = {
        "source_frames_read": frame_number,
        "processed_frames": processed_frames,
        "skipped_frames": skipped_frames,
        "frame_stride": args.frame_stride,
        "sampling_rate": sampling_rate,
        "source_throughput_fps": source_throughput_fps,
        "unique_accepted_plates": len(unique_plate_keys),
        "unique_plate_keys": sorted(unique_plate_keys),
        "total_detections": detected_count,
        "accepted": accepted_count,
        "retry": retry_count,
        "rejected": rejected_count,
        "average_detection_ms":
            average(detection_times),
        "average_ocr_ms":
            average(ocr_times),
        "average_validation_ms":
            average(validation_times),
        "average_pipeline_ms":
            average_pipeline_ms,
        "pipeline_fps": pipeline_fps,
        "actual_fps": actual_fps,
        "elapsed_seconds": elapsed_seconds,
        "stop_reason": stop_reason
    }

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_dir = (
        OUTPUT_DIR
        / f"{video_path.stem}_stride{args.frame_stride}_{timestamp}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    report = {
        "video": video_path.name,
        "source_fps": source_fps,
        "source_total_frames": total_frames,
        "resolution": {
            "width": width,
            "height": height
        },
        "initialization_ms": initialization_ms,
        "detection_device": detector.device,
        "ocr_device": ocr.device,
        "summary": summary,
        "frames": records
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
    print("Video Recognition Summary")
    print("=" * 75)

    print(f"Source frames read: {frame_number}")
    print(f"Processed frames: {processed_frames}")
    print(f"Skipped frames: {skipped_frames}")
    print(f"Frame stride: {args.frame_stride}")
    print(f"Sampling rate: {sampling_rate:.2%}")

    print(
        f"Source throughput FPS: "
        f"{source_throughput_fps:.2f}"
    )

    print(
        f"Unique accepted plates: "
        f"{len(unique_plate_keys)}"
    )

    for plate_key in sorted(unique_plate_keys):
        print(f"  - {plate_key}")
    print(f"Total detections: {detected_count}")
    print(f"Accepted: {accepted_count}")
    print(f"Retry: {retry_count}")
    print(f"Rejected: {rejected_count}")

    print("-" * 75)

    print(
        f"Average detection: "
        f"{average(detection_times):.2f} ms"
    )

    print(
        f"Average OCR: "
        f"{average(ocr_times):.2f} ms"
    )

    print(
        f"Average validation: "
        f"{average(validation_times):.4f} ms"
    )

    print(
        f"Average pipeline: "
        f"{average_pipeline_ms:.2f} ms"
    )

    print(f"Source FPS: {source_fps:.2f}")
    print(f"Pipeline FPS: {pipeline_fps:.2f}")
    print(f"Actual FPS: {actual_fps:.2f}")
    print(f"Elapsed: {elapsed_seconds:.2f} seconds")
    print(f"Stop reason: {stop_reason}")

    print("=" * 75)
    print(f"Report: {report_path}")
    print("Video recognition completed!")
    print("=" * 75)


if __name__ == "__main__":
    main()
