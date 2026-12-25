
import re
from dataclasses import dataclass

from app.core.normalization import normalize_plate


PLATE_PATTERN = re.compile(
    r"(?P<prefix>[1-9]?)"
    r"(?P<series>[ก-ฮ]{2})"
    r"(?P<number>[1-9][0-9]{0,3})"
)

INVALID_SERIES_CHARACTERS = {
    "ฤ",
    "ฦ"
}


@dataclass(frozen=True)
class PlateValidationResult:

    raw_text: str
    normalized_text: str
    is_valid: bool
    prefix: str | None
    series: str | None
    number: str | None
    reason: str


def invalid_result(
    raw_text: str,
    normalized_text: str,
    reason: str
) -> PlateValidationResult:

    return PlateValidationResult(
        raw_text=raw_text,
        normalized_text=normalized_text,
        is_valid=False,
        prefix=None,
        series=None,
        number=None,
        reason=reason
    )


def validate_plate(
    text: str
) -> PlateValidationResult:

    normalized = normalize_plate(text)

    if not normalized:

        return invalid_result(
            text,
            normalized,
            "empty_plate"
        )

    if not 3 <= len(normalized) <= 7:

        return invalid_result(
            text,
            normalized,
            "invalid_length"
        )

    match = PLATE_PATTERN.fullmatch(normalized)

    if match is None:

        return invalid_result(
            text,
            normalized,
            "invalid_format"
        )

    prefix = match.group("prefix")
    series = match.group("series")
    number = match.group("number")

    if any(
        char in INVALID_SERIES_CHARACTERS
        for char in series
    ):

        return invalid_result(
            text,
            normalized,
            "invalid_series_character"
        )

    return PlateValidationResult(
        raw_text=text,
        normalized_text=normalized,
        is_valid=True,
        prefix=prefix or None,
        series=series,
        number=number,
        reason="valid_format"
    )
