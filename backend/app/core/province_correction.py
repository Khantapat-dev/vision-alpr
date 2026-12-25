
from dataclasses import dataclass

from app.constants.provinces import THAI_PROVINCES

from app.core.normalization import normalize_province

from app.core.text_similarity import (
    levenshtein_distance,
    calculate_similarity
)


MIN_SIMILARITY = 0.80
MAX_EDIT_DISTANCE = 2
MIN_SCORE_GAP = 0.10
MIN_TEXT_LENGTH = 4


@dataclass(frozen=True)
class ProvinceCorrectionResult:

    raw_text: str
    normalized_text: str
    province: str | None
    status: str
    similarity: float
    edit_distance: int | None
    candidate: str | None
    reason: str


def correct_province(
    text: str
) -> ProvinceCorrectionResult:

    normalized = normalize_province(text)

    if normalized in THAI_PROVINCES:

        return ProvinceCorrectionResult(
            raw_text=text,
            normalized_text=normalized,
            province=normalized,
            status="exact",
            similarity=1.0,
            edit_distance=0,
            candidate=normalized,
            reason="exact_match"
        )

    if len(normalized) < MIN_TEXT_LENGTH:

        return ProvinceCorrectionResult(
            raw_text=text,
            normalized_text=normalized,
            province=None,
            status="unknown",
            similarity=0.0,
            edit_distance=None,
            candidate=None,
            reason="text_too_short"
        )

    candidates = []

    for province in THAI_PROVINCES:

        distance = levenshtein_distance(
            normalized,
            province
        )

        similarity = calculate_similarity(
            normalized,
            province
        )

        candidates.append({
            "province": province,
            "distance": distance,
            "similarity": similarity
        })

    candidates.sort(
        key=lambda item: (
            -item["similarity"],
            item["distance"]
        )
    )

    best = candidates[0]
    second = candidates[1]

    score_gap = (
        best["similarity"]
        - second["similarity"]
    )

    if best["similarity"] < MIN_SIMILARITY:
        reason = "low_similarity"

    elif best["distance"] > MAX_EDIT_DISTANCE:
        reason = "edit_distance_too_high"

    elif score_gap < MIN_SCORE_GAP:
        reason = "ambiguous_candidates"

    else:

        return ProvinceCorrectionResult(
            raw_text=text,
            normalized_text=normalized,
            province=best["province"],
            status="corrected",
            similarity=best["similarity"],
            edit_distance=best["distance"],
            candidate=best["province"],
            reason="fuzzy_match"
        )

    return ProvinceCorrectionResult(
        raw_text=text,
        normalized_text=normalized,
        province=None,
        status="unknown",
        similarity=best["similarity"],
        edit_distance=best["distance"],
        candidate=best["province"],
        reason=reason
    )
