
import re
import unicodedata


THAI_DIGIT_MAP = str.maketrans(
    "๐๑๒๓๔๕๖๗๘๙",
    "0123456789"
)

# Remove only explicitly allowed noise characters
PLATE_NOISE_PATTERN = re.compile(
    r"[\s,.\-_|:;]+"
)


def normalize_unicode(text: str) -> str:

    return unicodedata.normalize(
        "NFC",
        text
    )


def normalize_digits(text: str) -> str:

    return text.translate(
        THAI_DIGIT_MAP
    )


def normalize_plate(text: str) -> str:

    text = normalize_unicode(text)

    text = normalize_digits(text)

    text = PLATE_NOISE_PATTERN.sub(
        "",
        text
    )

    return text


def normalize_province(text: str) -> str:

    text = normalize_unicode(text)

    text = "".join(text.split())

    return text
