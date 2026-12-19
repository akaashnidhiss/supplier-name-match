"""Weighted evaluation.

Plain accuracy is the wrong metric when errors carry unequal cost. A run that
resolves 10,000 small line items correctly and mislabels one large contract
scores 99.99% and is still a bad run, because the reported spend for that
category is wrong by the size of the contract.

So this module reports two numbers side by side:

``accuracy``
    Share of mentions resolved correctly. One row, one vote.

``weighted_accuracy``
    Share of *weight* resolved correctly, where weight is the business
    magnitude on the mention -- spend, contract value, transaction count.

The gap between them is the number worth gating a release on. When weighted
accuracy trails plain accuracy, the errors are concentrated in the rows that
matter, and the average is hiding them.
"""

from __future__ import annotations

from dataclasses import dataclass

from .model import Decision, Mention, Resolution


@dataclass(frozen=True)
class Error:
    mention_id: str
    raw: str
    expected: str
    actual: str
    weight: float


@dataclass(frozen=True)
class Scorecard:
    total: int
    correct: int
    total_weight: float
    correct_weight: float
    abstained: int
    errors: tuple[Error, ...]

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total else 0.0

    @property
    def weighted_accuracy(self) -> float:
        return self.correct_weight / self.total_weight if self.total_weight else 0.0

    @property
    def weighted_gap(self) -> float:
        """How much worse the run is once weight is accounted for."""
        return self.accuracy - self.weighted_accuracy

    @property
    def largest_error(self) -> Error | None:
        return max(self.errors, key=lambda item: item.weight, default=None)

    def summary(self) -> dict[str, object]:
        largest = self.largest_error
        return {
            "total": self.total,
            "accuracy": round(self.accuracy, 4),
            "weighted_accuracy": round(self.weighted_accuracy, 4),
            "weighted_gap": round(self.weighted_gap, 4),
            "abstained": self.abstained,
            "errors": len(self.errors),
            "largest_error": None
            if largest is None
            else {"raw": largest.raw, "weight": largest.weight, "got": largest.actual},
        }

    def gate(self, *, min_weighted_accuracy: float) -> tuple[bool, str]:
        """CI gate. Weighted accuracy is what passes or fails a build."""
        if self.weighted_accuracy >= min_weighted_accuracy:
            return True, (
                f"PASS weighted_accuracy={self.weighted_accuracy:.4f} "
                f">= {min_weighted_accuracy:.4f}"
            )
        largest = self.largest_error
        detail = "" if largest is None else f"; largest miss {largest.raw!r} at weight {largest.weight:,.0f}"
        return False, (
            f"FAIL weighted_accuracy={self.weighted_accuracy:.4f} "
            f"< {min_weighted_accuracy:.4f} (plain accuracy {self.accuracy:.4f}{detail})"
        )


def score(
    mentions: list[Mention],
    resolutions: list[Resolution],
    truth: dict[str, str],
    *,
    abstention_counts_as_error: bool = False,
) -> Scorecard:
    """Score a run against labelled truth keyed by raw name.

    Args:
        abstention_counts_as_error: Whether a declined row is a miss. Default
            is ``False``, because an abstention is routed to a human and does
            not enter the client's numbers -- it costs review time, not
            correctness. Set it to ``True`` to measure automation coverage
            rather than correctness.
    """
    weights = {mention.mention_id: mention.weight for mention in mentions}
    total = correct = abstained = 0
    total_weight = correct_weight = 0.0
    errors: list[Error] = []

    for resolution in resolutions:
        expected = truth.get(resolution.raw)
        if expected is None:
            continue
        weight = weights.get(resolution.mention_id, 1.0)

        if resolution.decision is Decision.ABSTAINED and not abstention_counts_as_error:
            abstained += 1
            continue

        total += 1
        total_weight += weight
        if resolution.canonical == expected:
            correct += 1
            correct_weight += weight
        else:
            errors.append(
                Error(
                    mention_id=resolution.mention_id,
                    raw=resolution.raw,
                    expected=expected,
                    actual=resolution.canonical,
                    weight=weight,
                )
            )

    return Scorecard(
        total=total,
        correct=correct,
        total_weight=total_weight,
        correct_weight=correct_weight,
        abstained=abstained,
        errors=tuple(sorted(errors, key=lambda item: -item.weight)),
    )
