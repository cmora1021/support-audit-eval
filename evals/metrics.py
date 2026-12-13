"""Agreement metrics between two raters on an ordinal scale.

Pure functions over two equal-length score sequences. By convention the first rater is
the human (rows of the confusion matrix) and the second is the judge (columns).
"""

from collections.abc import Sequence

from judge.schema import SCORES

N_CATEGORIES = len(SCORES)


def _check(human: Sequence[int], judge: Sequence[int], k: int) -> None:
    if len(human) != len(judge):
        raise ValueError(f"rating sequences differ in length: {len(human)} vs {len(judge)}")
    for score in (*human, *judge):
        if not 0 <= score < k:
            raise ValueError(f"score {score!r} is outside 0..{k - 1}")


def confusion_matrix(
    human: Sequence[int], judge: Sequence[int], k: int = N_CATEGORIES
) -> list[list[int]]:
    """matrix[h][j] = number of items the human scored h and the judge scored j."""
    _check(human, judge, k)
    matrix = [[0] * k for _ in range(k)]
    for h, j in zip(human, judge, strict=True):
        matrix[h][j] += 1
    return matrix


def exact_match_rate(human: Sequence[int], judge: Sequence[int]) -> float | None:
    """Share of items with identical scores, or None when there are no items."""
    if len(human) != len(judge):
        raise ValueError(f"rating sequences differ in length: {len(human)} vs {len(judge)}")
    if not human:
        return None
    return sum(h == j for h, j in zip(human, judge, strict=True)) / len(human)


def weighted_kappa(
    human: Sequence[int],
    judge: Sequence[int],
    k: int = N_CATEGORIES,
    weights: str = "quadratic",
) -> float | None:
    """Weighted Cohen's kappa: 1 - (observed disagreement / chance disagreement).

    Disagreement between scores i and j is weighted |i - j| / (k - 1) for "linear" and
    its square for "quadratic", so a 0-vs-2 miss costs more than a 0-vs-1 miss.

    Returns None when kappa is undefined: no items, or both raters gave every item the
    same single score, which leaves no chance disagreement to compare against.
    """
    if weights not in ("quadratic", "linear"):
        raise ValueError(f"weights must be 'quadratic' or 'linear', not {weights!r}")
    matrix = confusion_matrix(human, judge, k)
    total = len(human)
    if total == 0:
        return None

    power = 2 if weights == "quadratic" else 1
    row_totals = [sum(row) for row in matrix]
    column_totals = [sum(matrix[i][j] for i in range(k)) for j in range(k)]

    observed = 0.0
    expected = 0.0
    for i in range(k):
        for j in range(k):
            weight = (abs(i - j) / (k - 1)) ** power
            observed += weight * matrix[i][j]
            expected += weight * row_totals[i] * column_totals[j] / total
    if expected == 0:
        return None
    return 1 - observed / expected
