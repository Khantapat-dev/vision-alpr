
import argparse
import json

from pathlib import Path
from datetime import datetime
from statistics import mean
from time import perf_counter

import cv2

from app.services.plate_tracker import (
    PlateTrackingService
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
    / "tracking_service"
)


def main():

    parser = argparse.ArgumentParser(
        description="Vision - Tracking Service Test"
    )

    parser.add_argument(
        "video",
        type=Path
    )

    args = parser.parse_args()

    video_path = args.video.expanduser().resolve()

    if not video_path.is_file():
        raise FileNotFoundError(video_path)

    print("=" * 75)
    print("Vision - Plate Tracking Service")
    print("=" * 75)

    start = perf_counter()

    tracker = PlateTrackingService(
        model_path=MODEL_PATH
    )

    initialization_ms = (
        perf_counter() - start
    ) * 1000

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():

        cap.release()

        raise RuntimeError(
            f"Unable to open video: {video_path}"
        )

    source_fps = cap.get(cv2.CAP_PROP_FPS)

    print(f"Video: {video_path.name}")
    print(f"Device: {tracker.device}")
    print(f"Source FPS: {source_fps:.2f}")

    print(
        f"Initialization: "
        f"{initialization_ms:.2f} ms"
    )

    frame_number = 0
    total_observations = 0

    inference_times = []
    processing_times = []

    track_history = {}

    stop_reason = "end_of_video"

    run_start = perf_counter()

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            frame_number += 1

            result = tracker.track(frame)

            inference_times.append(
                result.inference_ms
            )

            processing_times.append(
                result.processing_ms
            )

            total_observations += result.total

            for track in result.tracks:

                track_id = track.track_id

                if track_id not in track_history:

                    track_history[track_id] = {
                        "first_frame": frame_number,
                        "last_frame": frame_number,
                        "observations": 0,
                        "confidences": [],
                        "sharpness_values": [],
                        "best_sharpness": -1.0,
                        "best_frame": None,
                        "best_crop": None,
                        "best_confidence": None
                    }

                    print(
                        f"NEW TRACK | "
                        f"ID: {track_id} | "
                        f"Frame: {frame_number}"
                    )

                history = track_history[track_id]

                history["last_frame"] = frame_number
                history["observations"] += 1

                history["confidences"].append(
                    track.confidence
                )

                history["sharpness_values"].append(
                    track.sharpness
                )

                # Keep the sharpest crop for each track

                if (
                    track.sharpness
                    > history["best_sharpness"]
                ):

                    history["best_sharpness"] = (
                        track.sharpness
                    )

                    history["best_frame"] = frame_number

                    history["best_crop"] = (
                        track.crop.copy()
                    )

                    history["best_confidence"] = (
                        track.confidence
                    )

            print(
                f"Frame {frame_number:04d} | "
                f"Tracks: {result.total} | "
                f"IDs: {result.track_ids} | "
                f"Processing: "
                f"{result.processing_ms:.2f} ms"
            )

    except KeyboardInterrupt:

        stop_reason = "keyboard_interrupt"

    finally:

        cap.release()

    elapsed_seconds = perf_counter() - run_start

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

    track_summaries = []

    print("=" * 75)
    print("Track Quality Summary")
    print("=" * 75)

    for track_id, history in sorted(
        track_history.items()
    ):

        crop = history["best_crop"]

        crop_path = (
            output_dir
            / f"track_{track_id:03d}.png"
        )

        if not cv2.imwrite(str(crop_path), crop):
            raise IOError(
                f"Failed to save {crop_path}"
            )

        average_confidence = mean(
            history["confidences"]
        )

        average_sharpness = mean(
            history["sharpness_values"]
        )

        track_summary = {
            "track_id": track_id,
            "first_frame": history["first_frame"],
            "last_frame": history["last_frame"],
            "observations": history["observations"],
            "average_confidence": average_confidence,
            "average_sharpness": average_sharpness,
            "best_frame": history["best_frame"],
            "best_sharpness": history["best_sharpness"],
            "best_confidence": history["best_confidence"],
            "crop_width": crop.shape[1],
            "crop_height": crop.shape[0],
            "crop_filename": crop_path.name
        }

        track_summaries.append(track_summary)

        print("-" * 75)
        print(f"Track ID: {track_id}")

        print(
            f"Frames: {history['first_frame']}"
            f"-{history['last_frame']}"
        )

        print(
            f"Observations: "
            f"{history['observations']}"
        )

        print(
            f"Average confidence: "
            f"{average_confidence:.2%}"
        )

        print(
            f"Average sharpness: "
            f"{average_sharpness:.2f}"
        )

        print(
            f"Best frame: "
            f"{history['best_frame']}"
        )

        print(
            f"Best sharpness: "
            f"{history['best_sharpness']:.2f}"
        )

        print(
            f"Best confidence: "
            f"{history['best_confidence']:.2%}"
        )

        print(
            f"Crop size: "
            f"{crop.shape[1]}x{crop.shape[0]}"
        )

        print(f"Saved crop: {crop_path.name}")

    average_inference_ms = (
        mean(inference_times)
        if inference_times else 0.0
    )

    average_processing_ms = (
        mean(processing_times)
        if processing_times else 0.0
    )

    actual_fps = (
        len(processing_times) / elapsed_seconds
        if elapsed_seconds > 0 else 0.0
    )

    summary = {
        "processed_frames": len(processing_times),
        "unique_track_ids": len(track_history),
        "total_observations": total_observations,
        "average_inference_ms": average_inference_ms,
        "average_processing_ms": average_processing_ms,
        "actual_fps": actual_fps,
        "elapsed_seconds": elapsed_seconds,
        "stop_reason": stop_reason
    }

    report = {
        "video": video_path.name,
        "device": tracker.device,
        "source_fps": source_fps,
        "initialization_ms": initialization_ms,
        "summary": summary,
        "tracks": track_summaries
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
    print("Tracking Service Summary")
    print("=" * 75)

    print(f"Processed frames: {len(processing_times)}")
    print(f"Unique track IDs: {len(track_history)}")
    print(f"Total observations: {total_observations}")

    print(
        f"Average inference: "
        f"{average_inference_ms:.2f} ms"
    )

    print(
        f"Average processing: "
        f"{average_processing_ms:.2f} ms"
    )

    print(f"Actual FPS: {actual_fps:.2f}")
    print(f"Elapsed: {elapsed_seconds:.2f}s")
    print(f"Stop reason: {stop_reason}")
    print("=" * 75)
    print(f"Output: {output_dir}")
    print(f"Report: {report_path}")
    print("Tracking service completed!")
    print("=" * 75)


if __name__ == "__main__":
    main()
