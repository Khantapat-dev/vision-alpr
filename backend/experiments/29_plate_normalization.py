
from app.core.normalization import (
    normalize_plate,
    normalize_province
)


PLATE_TEST_CASES = [
    ("7 ขฎ 1971", "7ขฎ1971"),
    ("ดส 1067", "ดส1067"),
    ("กร4206,", "กร4206"),
    ("|7ขฎ1971|", "7ขฎ1971"),
    ("๓ขส๙๑๙๑", "3ขส9191"),
    ("  กร 4206  ", "กร4206"),
    ("7ขฎ-1971", "7ขฎ1971"),
    ("7ขฏ1971", "7ขฏ1971"),
    ("ABC1234", "ABC1234"),
    ("กรงเทพมหานครย4992", "กรงเทพมหานครย4992"),
    ("", "")
]

PROVINCE_TEST_CASES = [
    (" กรุงเทพมหานคร ", "กรุงเทพมหานคร"),
    ("สุราษฎร์ธานี", "สุราษฎร์ธานี"),
    ("กรุงเทพมทานคร", "กรุงเทพมทานคร"),
    ("", "")
]


def run_tests(name, test_cases, normalize):

    passed = 0

    print("=" * 65)
    print(name)
    print("=" * 65)

    for raw, expected in test_cases:

        result = normalize(raw)

        success = result == expected

        if success:
            passed += 1

        print("-" * 65)
        print(f"Raw:        {raw!r}")
        print(f"Expected:   {expected!r}")
        print(f"Normalized: {result!r}")
        print(
            f"Status: {'PASS' if success else 'FAIL'}"
        )

    print("=" * 65)
    print(f"Passed: {passed}/{len(test_cases)}")

    return passed


def main():

    plate_passed = run_tests(
        "Vision - Plate Normalization",
        PLATE_TEST_CASES,
        normalize_plate
    )

    province_passed = run_tests(
        "Vision - Province Normalization",
        PROVINCE_TEST_CASES,
        normalize_province
    )

    total = (
        len(PLATE_TEST_CASES)
        + len(PROVINCE_TEST_CASES)
    )

    passed = plate_passed + province_passed

    print("=" * 65)
    print("Normalization Test Summary")
    print("=" * 65)
    print(f"Total: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {total - passed}")
    print(f"Success rate: {passed / total:.2%}")
    print("=" * 65)

    if passed != total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
