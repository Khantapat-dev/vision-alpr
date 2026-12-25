
def levenshtein_distance(
    source: str,
    target: str
) -> int:

    previous = list(range(len(target) + 1))

    for i, source_char in enumerate(source, start=1):

        current = [i]

        for j, target_char in enumerate(target, start=1):

            insertion = current[j - 1] + 1
            deletion = previous[j] + 1

            substitution = (
                previous[j - 1]
                + (source_char != target_char)
            )

            current.append(
                min(insertion, deletion, substitution)
            )

        previous = current

    return previous[-1]


def calculate_similarity(
    source: str,
    target: str
) -> float:

    max_length = max(len(source), len(target))

    if max_length == 0:
        return 1.0

    distance = levenshtein_distance(
        source,
        target
    )

    return 1.0 - (distance / max_length)
