
from app.core.recognition_validation import (
    RecognitionInput,
    RecognitionStatus,
    validate_recognition
)


TEST_CASES = [

    # name, input, expected status, expected reason

    (
        "Valid recognition",
        RecognitionInput(
            "7ขฎ1971",
            "กรุงเทพมหานคร",
            0.95,
            0.92
        ),
        RecognitionStatus.ACCEPTED,
        "recognition_accepted"
    ),

    (
        "Plate normalization",
        RecognitionInput(
            "กร4206,",
            "สุราษฎร์ธานี",
            0.95,
            0.90
        ),
        RecognitionStatus.ACCEPTED,
        "recognition_accepted"
    ),

    (
        "Province correction",
        RecognitionInput(
            "7ขฎ1971",
            "กรุงเหพมหานคร",
            0.89,
            0.99
        ),
        RecognitionStatus.ACCEPTED,
        "recognition_accepted"
    ),

    (
        "Low plate confidence",
        RecognitionInput(
            "7ขฎ1971",
            "กรุงเทพมหานคร",
            0.79,
            0.95
        ),
        RecognitionStatus.RETRY,
        "low_plate_confidence"
    ),

    (
        "Low province confidence",
        RecognitionInput(
            "7ขฎ1971",
            "กรุงเทพมหานคร",
            0.95,
            0.69
        ),
        RecognitionStatus.RETRY,
        "low_province_confidence"
    ),

    (
        "Unknown province",
        RecognitionInput(
            "กร4206",
            "ครากรัตปี",
            0.95,
            0.90
        ),
        RecognitionStatus.RETRY,
        "unknown_province"
    ),

    (
        "Missing province",
        RecognitionInput(
            "กร4206",
            "",
            0.95,
            0.0
        ),
        RecognitionStatus.RETRY,
        "unknown_province"
    ),

    (
        "Invalid plate format",
        RecognitionInput(
            "30ส9191",
            "กรุงเทพมหานคร",
            0.95,
            0.90
        ),
        RecognitionStatus.REJECTED,
        "invalid_format"
    ),

    (
        "Invalid plate length",
        RecognitionInput(
            "กรงเทพมหานครย4992",
            "กรุงเทพมหานคร",
            0.84,
            0.90
        ),
        RecognitionStatus.REJECTED,
        "invalid_length"
    ),

    (
        "Empty plate",
        RecognitionInput(
            "",
            "กรุงเทพมหานคร",
            0.0,
            0.90
        ),
        RecognitionStatus.REJECTED,
        "empty_plate"
    ),

    (
        "Negative confidence",
        RecognitionInput(
            "กร4206",
            "สุราษฎร์ธานี",
            -0.1,
            0.90
        ),
        RecognitionStatus.REJECTED,
        "invalid_confidence"
    ),

    (
        "Confidence above maximum",
        RecognitionInput(
            "กร4206",
            "สุราษฎร์ธานี",
            1.2,
            0.90
        ),
        RecognitionStatus.REJECTED,
        "invalid_confidence"
    ),

    (
        "NaN confidence",
        RecognitionInput(
            "กร4206",
            "สุราษฎร์ธานี",
            float("nan"),
            0.90
        ),
        RecognitionStatus.REJECTED,
        "invalid_confidence"
    ),

    (
        "Infinite confidence",
        RecognitionInput(
            "กร4206",
            "สุราษฎร์ธานี",
            0.95,
            float("inf")
        ),
        RecognitionStatus.REJECTED,
        "invalid_confidence"
    ),

    (
        "Confidence boundary",
        RecognitionInput(
            "กร4206",
            "สุราษฎร์ธานี",
            0.80,
            0.70
        ),
        RecognitionStatus.ACCEPTED,
        "recognition_accepted"
    )
]


def main():

    print("=" * 75)
    print("Vision - Recognition Result Validation")
    print("=" * 75)

    passed = 0

    for (
        name,
        data,
        expected_status,
        expected_reason
    ) in TEST_CASES:

        result = validate_recognition(data)

        expected_key = (
            f"{result.plate}:{result.province}"
            if expected_status == RecognitionStatus.ACCEPTED
            else None
        )

        success = (
            result.status == expected_status
            and result.reason == expected_reason
            and result.plate_key == expected_key
        )

        if success:
            passed += 1

        print("-" * 75)
        print(f"Test case: {name}")

        print(f"Raw plate: {result.raw_plate}")
        print(f"Raw province: {result.raw_province}")

        print(f"Plate: {result.plate}")
        print(f"Province: {result.province}")

        print(
            f"Plate confidence: "
            f"{result.plate_confidence:.2%}"
        )

        print(
            f"Province confidence: "
            f"{result.province_confidence:.2%}"
        )

        print(
            f"Province similarity: "
            f"{result.province_similarity:.2%}"
        )

        print(f"Plate valid: {result.plate_valid}")
        print(f"Province status: {result.province_status}")

        print(f"Expected: {expected_status.value}")
        print(f"Status: {result.status.value}")
        print(f"Reason: {result.reason}")

        print(f"Plate key: {result.plate_key}")

        print(
            f"Test: {'PASS' if success else 'FAIL'}"
        )

    total = len(TEST_CASES)

    print("=" * 75)
    print("Recognition Validation Test Summary")
    print("=" * 75)

    print(f"Total: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {total - passed}")
    print(f"Success rate: {passed / total:.2%}")

    print("=" * 75)

    if passed != total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
