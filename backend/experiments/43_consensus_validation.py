
from app.services.plate_consensus import (
    PlateConsensusService
)

from app.core.recognition_validation import (
    RecognitionInput,
    validate_recognition
)


def main():

    service = PlateConsensusService()

    observations = [
        # Track ID, Frame, Plate, Province,
        # Plate confidence, Province confidence

        (1, 1, "กร6489", "", 0.95, 0.0),
        (1, 6, "กร6489", "", 0.92, 0.0),
        (1, 11, "กร6489", "", 0.91, 0.0),
        (1, 16, "กร6489", "", 0.94, 0.0),

        (3, 25, "54415", "", 0.95, 0.0),

        (3, 40, "8กธ4415", "", 0.93, 0.0),

        (3, 45, "8กธ4415",
         "กรุงเทพมหานคร", 0.95, 0.92),

        (3, 50, "8กธ4415",
         "กรุงเทพมหานคร", 0.96, 0.94),

        (3, 55, "8กธ4415", "", 0.92, 0.0),
        (3, 60, "8กธ4415", "", 0.91, 0.0),

        (6, 108, "5กผ4774", "", 0.92, 0.0),

        (6, 120, "5กผ4774",
         "กรุงเทพมหานคร", 0.95, 0.91),

        (6, 130, "5กผ4774", "", 0.90, 0.0),

        (11, 193, "ATL8886", "", 0.95, 0.0),
        (11, 198, "AULBRBE", "", 0.92, 0.0),
        (11, 204, "4U48886", "", 0.90, 0.0)
    ]

    print("=" * 75)
    print("Vision - Consensus Validation")
    print("=" * 75)

    for (
        track_id,
        frame_number,
        plate,
        province,
        plate_confidence,
        province_confidence
    ) in observations:

        recognition = validate_recognition(
            RecognitionInput(
                raw_plate=plate,
                raw_province=province,
                plate_confidence=plate_confidence,
                province_confidence=province_confidence
            )
        )

        result = service.observe(
            track_id=track_id,
            frame_number=frame_number,
            recognition=recognition
        )

        print(
            f"Frame {frame_number:04d} | "
            f"Track {track_id:02d} | "
            f"OCR: {recognition.status.value.upper()} | "
            f"Consensus: {result.status.value.upper()}"
        )

    print("=" * 75)
    print("Consensus Summary")
    print("=" * 75)

    for result in service.get_results():

        state = service.get_state(
            result.track_id
        )

        print("-" * 75)

        print(f"Track ID: {result.track_id}")

        print(
            f"Status: {result.status.value.upper()}"
        )

        print(
            f"Total observations: "
            f"{result.total_observations}"
        )

        print(
            f"Eligible plate observations: "
            f"{state.eligible_plate_observations}"
        )

        print(
            f"Eligible province observations: "
            f"{state.eligible_province_observations}"
        )

        print(
            f"Plate: {result.plate or 'UNKNOWN'}"
        )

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

    results = service.get_results()

    confirmed = [
        result for result in results
        if result.is_confirmed
    ]

    print("=" * 75)

    print(f"Total tracks: {len(results)}")

    print(f"Confirmed tracks: {len(confirmed)}")

    for result in confirmed:

        print(f"  - {result.plate_key}")

    print("=" * 75)
    print("Consensus validation completed!")
    print("=" * 75)


if __name__ == "__main__":
    main()
