
from app.core.plate_validation import validate_plate


TEST_CASES = [
    # Valid plates
    ("7ขฎ1971", True, "valid_format"),
    ("ดส1067", True, "valid_format"),
    ("ษฮ4992", True, "valid_format"),
    ("3ขส9191", True, "valid_format"),
    ("กร4206", True, "valid_format"),
    ("กข1", True, "valid_format"),
    ("กข12", True, "valid_format"),
    ("กข123", True, "valid_format"),
    ("กข9999", True, "valid_format"),

    # Normalization
    ("กร4206,", True, "valid_format"),
    ("7 ขฎ 1971", True, "valid_format"),
    ("|7ขฎ1971|", True, "valid_format"),
    ("๓ขส๙๑๙๑", True, "valid_format"),

    # Valid format but potentially incorrect OCR
    ("7ขฏ1971", True, "valid_format"),

    # Invalid format
    ("ABC1234", False, "invalid_format"),
    ("30ส9191", False, "invalid_format"),
    ("กข0000", False, "invalid_format"),
    ("0กข1234", False, "invalid_format"),
    ("ก1234", False, "invalid_format"),
    ("กขค1234", False, "invalid_format"),
    ("123456", False, "invalid_format"),
    ("กข0123", False, "invalid_format"),

    # Invalid characters
    ("ฤก1234", False, "invalid_series_character"),
    ("กฦ1234", False, "invalid_series_character"),

    # Invalid length
    ("กข", False, "invalid_length"),
    ("12กข1234", False, "invalid_length"),
    ("กรงเทพมหานครย4992", False, "invalid_length"),

    # Empty input
    ("", False, "empty_plate"),
    ("   ", False, "empty_plate"),
    ("|||", False, "empty_plate")
]


def main():

    print("=" * 70)
    print("Vision - License Plate Validation")
    print("=" * 70)

    passed = 0

    for raw, expected_valid, expected_reason in TEST_CASES:

        result = validate_plate(raw)

        success = (
            result.is_valid == expected_valid
            and result.reason == expected_reason
        )

        if success:
            passed += 1

        print("-" * 70)
        print(f"Raw: {raw!r}")
        print(f"Normalized: {result.normalized_text}")
        print(f"Expected valid: {expected_valid}")
        print(f"Actual valid: {result.is_valid}")
        print(f"Prefix: {result.prefix}")
        print(f"Series: {result.series}")
        print(f"Number: {result.number}")
        print(f"Reason: {result.reason}")
        print(f"Test: {'PASS' if success else 'FAIL'}")

    total = len(TEST_CASES)

    print("=" * 70)
    print("Plate Validation Test Summary")
    print("=" * 70)
    print(f"Total: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {total - passed}")
    print(f"Success rate: {passed / total:.2%}")
    print("=" * 70)

    if passed != total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
