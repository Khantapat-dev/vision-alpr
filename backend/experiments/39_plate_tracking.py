
import argparse
import json

from pathlib import Path
from datetime import datetime
from statistics import mean
from time import perf_counter

import cv2
import torch

from ultralytics import YOLO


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
    / "plate_tracking"
)


def parse_arguments():

    parser = argparse.ArgumentParser(
        description="Vision - Plate Tracking"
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
        "--no-preview",
        action="store_true"
    )

    return parser.parse_args()


def get_device():

    if torch.backends.mps.is_available():
        return "mps"

    return "cpu"


def get_track_color(track_id):

    return (
        (track_id * 73) % 200 + 55,
        (track_id * 137) % 200 + 55,
        (track_id * 199) % 200 + 55
    )


def synchronize(device):

    if device == "mps":
        torch.mps.synchronize()


def main():

    args = parse_arguments()

    video_path = args.video.expanduser().resolve()

    if not video_path.is_file():
        raise FileNotFoundError(video_path)

    device = args.device or get_device()

    print("=" * 75)
    print("Vision - ByteTrack Plate Tracking")
    print("=" * 75)

    # Initialize model once

    initialization_start = perf_counter()

    model = YOLO(str(MODEL_PATH))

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
    print(f"Device: {device}")
    print("Tracker: ByteTrack")

    print(
        f"Initialization: "
        f"{initialization_ms:.2f} ms"
    )

    print("=" * 75)

    frame_number = 0

    total_tracked_observations = 0

    tracking_times = []

    track_history = {}

    frame_records = []

    stop_reason = "end_of_video"

    run_start = perf_counter()

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            frame_number += 1

            # Detection + Tracking

            synchronize(device)

            tracking_start = perf_counter()

            results = model.track(
                source=frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=0.10,
                imgsz=640,
                device=device,
                verbose=False
            )

            synchronize(device)

            tracking_ms = (
                perf_counter() - tracking_start
            ) * 1000

            tracking_times.append(tracking_ms)

            result = results[0]

            boxes = result.boxes

            current_tracks = []

            preview = (
                frame.copy()
                if not args.no_preview
                else None
            )

            timestamp_ms = cap.get(
                cv2.CAP_PROP_POS_MSEC
            )

            if boxes is not None and boxes.id is not None:

                coordinates = (
                    boxes.xyxy.cpu().numpy()
                )

                track_ids = (
                    boxes.id.int().cpu().tolist()
                )

                confidences = (
                    boxes.conf.cpu().tolist()
                )

                for bbox, track_id, confidence in zip(
                    coordinates,
                    track_ids,
                    confidences
                ):

                    x1, y1, x2, y2 = map(
                        int,
                        bbox
                    )

                    total_tracked_observations += 1

                    # Register a new track

                    if track_id not in track_history:

                        track_history[track_id] = {
                            "track_id": track_id,
                            "first_frame": frame_number,
                            "last_frame": frame_number,
                            "first_seen_ms": timestamp_ms,
                            "last_seen_ms": timestamp_ms,
                            "observations": 0,
                            "confidences": []
                        }

                        print(
                            f"NEW TRACK | "
                            f"ID: {track_id} | "
                            f"Frame: {frame_number}"
                        )

                    # Update existing track

                    history = track_history[track_id]

                    history["last_frame"] = frame_number

                    history["last_seen_ms"] = timestamp_ms

                    history["observations"] += 1

                    history["confidences"].append(
                        confidence
                    )

                    current_tracks.append({
                        "track_id": track_id,
                        "bbox": [
                            x1, y1, x2, y2
                        ],
                        "confidence": confidence
                    })

                    # Draw bounding box

                    if preview is not None:

                        color = get_track_color(
                            track_id
                        )

                        cv2.rectangle(
                            preview,
                            (x1, y1),
                            (x2, y2),
                            color,
                            2
                        )

                        label = (
                            f"ID: {track_id} "
                            f"{confidence:.0%}"
                        )

                        cv2.putText(
                            preview,
                            label,
                            (x1, max(20, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            color,
                            2
                        )

            frame_records.append({
                "frame": frame_number,
                "timestamp_ms": timestamp_ms,
                "tracking_ms": tracking_ms,
                "tracks": current_tracks
            })

            tracking_fps = (
                1000 / mean(tracking_times)
            )

            print(
                f"Frame {frame_number:04d} | "
                f"Tracks: {len(current_tracks)} | "
                f"IDs: "
                f"{[item['track_id'] for item in current_tracks]} | "
                f"Latency: {tracking_ms:.2f} ms"
            )

            if preview is not None:

                lines = [
                    f"Frame: {frame_number}",
                    f"Source FPS: {source_fps:.2f}",
                    f"Tracking FPS: {tracking_fps:.2f}",
                    f"Current tracks: {len(current_tracks)}",
                    f"Total track IDs: {len(track_history)}"
                ]

                cv2.rectangle(
                    preview,
                    (0, 0),
                    (310, 145),
                    (0, 0, 0),
                    -1
                )

                for index, line in enumerate(lines):

                    cv2.putText(
                        preview,
                        line,
                        (10, 25 + index * 26),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA
                    )

                cv2.imshow(
                    "Vision - ByteTrack",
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

    average_tracking_ms = (
        mean(tracking_times)
        if tracking_times
        else 0.0
    )

    tracking_fps = (
        1000 / average_tracking_ms
        if average_tracking_ms > 0
        else 0.0
    )

    actual_fps = (
        len(tracking_times) / elapsed_seconds
        if elapsed_seconds > 0
        else 0.0
    )

    track_summaries = []

    print("=" * 75)
    print("Track History")
    print("=" * 75)

    for track_id, history in sorted(
        track_history.items()
    ):

        duration_seconds = max(
            0.0,
            (
                history["last_seen_ms"]
                - history["first_seen_ms"]
            ) / 1000
        )

        average_confidence = mean(
            history["confidences"]
        )

        track_summary = {
            "track_id": track_id,
            "first_frame": history["first_frame"],
            "last_frame": history["last_frame"],
            "observations": history["observations"],
            "duration_seconds": duration_seconds,
            "average_confidence": average_confidence
        }

        track_summaries.append(track_summary)

        print(
            f"Track ID: {track_id} | "
            f"Frames: {history['first_frame']}"
            f"-{history['last_frame']} | "
            f"Observations: {history['observations']} | "
            f"Duration: {duration_seconds:.2f}s | "
            f"Confidence: {average_confidence:.2%}"
        )

    summary = {
        "processed_frames": len(tracking_times),
        "unique_track_ids": len(track_history),
        "total_tracked_observations":
            total_tracked_observations,
        "average_tracking_ms": average_tracking_ms,
        "tracking_fps": tracking_fps,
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

    report = {
        "video": video_path.name,
        "device": device,
        "tracker": "bytetrack",
        "detection_confidence": 0.10,
        "source_fps": source_fps,
        "source_total_frames": total_frames,
        "initialization_ms": initialization_ms,
        "summary": summary,
        "tracks": track_summaries,
        "frames": frame_records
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
    print("Plate Tracking Summary")
    print("=" * 75)

    print(
        f"Processed frames: "
        f"{len(tracking_times)}"
    )

    print(
        f"Unique track IDs: "
        f"{len(track_history)}"
    )

    print(
        f"Tracked observations: "
        f"{total_tracked_observations}"
    )

    print("-" * 75)

    print(
        f"Average tracking: "
        f"{average_tracking_ms:.2f} ms"
    )

    print(f"Source FPS: {source_fps:.2f}")
    print(f"Tracking FPS: {tracking_fps:.2f}")
    print(f"Actual FPS: {actual_fps:.2f}")

    print(
        f"Elapsed: "
        f"{elapsed_seconds:.2f} seconds"
    )

    print(f"Stop reason: {stop_reason}")

    print("=" * 75)
    print(f"Report: {report_path}")
    print("Plate tracking completed!")
    print("=" * 75)


if __name__ == "__main__":
    main()
