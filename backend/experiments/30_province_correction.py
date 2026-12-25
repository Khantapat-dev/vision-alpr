
from app.constants.provinces import THAI_PROVINCES

from app.core.province_correction import (
    correct_province
)


TEST_CASES = [
    ("กรุงเทพมหานคร", "กรุงเทพมหานคร", "exact"),
    ("สุราษฎร์ธานี", "สุราษฎร์ธานี", "exact"),
    (" เชียงใหม่ ", "เชียงใหม่", "exact"),

    ("กรุงเหพมหานคร", "กรุงเทพมหานคร", "corrected"),
    ("กรงเทพมหานคร", "กรุงเทพมหานคร", "corrected"),
    ("กรุงเทพมทานคร", "กรุงเทพมหานคร", "corrected"),
    ("กรงเทพมทานคร", "กรุงเทพมหานคร", "corrected"),
    ("เชียงใหม", "เชียงใหม่", "corrected"),
    ("ระยง", "ระยอง", "corrected"),

    ("ครากรัตปี", None, "unknown"),
    ("กรุงเทพ", None, "unknown"),
    ("4DCAR", None, "unknown"),
    ("123456", None, "unknown"),
    ("", None, "unknown"),
    ("กท", None, "unknown")
]


def main():

    print("=" * 70)
    print("Vision - Province Correction")
    print("=" * 70)

    print(f"Total provinces: {len(THAI_PROVINCES)}")

    assert len(THAI_PROVINCES) == 77
    assert len(set(THAI_PROVINCES)) == 77

    passed = 0

    for raw, expected, expected_status in TEST_CASES:

        result = correct_province(raw)

        success = (
            result.province == expected
            and result.status == expected_status
        )

        if success:
            passed += 1

        print("-" * 70)
        print(f"Raw: {raw!r}")
        print(f"Expected: {expected}")
        print(f"Province: {result.province}")
        print(f"Status: {result.status}")
        print(f"Candidate: {result.candidate}")
        print(f"Similarity: {result.similarity:.2%}")
        print(f"Edit distance: {result.edit_distance}")
        print(f"Reason: {result.reason}")
        print(f"Test: {'PASS' if success else 'FAIL'}")

    exact_passed = sum(
        correct_province(province).province == province
        and correct_province(province).status == "exact"
        for province in THAI_PROVINCES
    )

    total = len(TEST_CASES) + len(THAI_PROVINCES)
    total_passed = passed + exact_passed

    print("=" * 70)
    print("Province Correction Test Summary")
    print("=" * 70)

    print(f"Custom tests: {passed}/{len(TEST_CASES)}")
    print(f"Dictionary tests: {exact_passed}/77")
    print(f"Total: {total}")
    print(f"Passed: {total_passed}")
    print(f"Failed: {total - total_passed}")
    print(f"Success rate: {total_passed / total:.2%}")

    print("=" * 70)

    if total_passed != total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
