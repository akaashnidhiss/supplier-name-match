"""Core value objects shared by every workflow step.

The workflow is deliberately data-in/data-out: each step consumes and returns
plain frozen dataclasses, so a step can be tested, replayed, or replaced
without standing up the rest of the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any


class Decision(str, Enum):
    """How a mention was resolved.

    The value is written into every output row. It is the primary operational
    metric: a healthy, warm workflow resolves most mentions through the
    ``GOLDEN_*`` paths and spends inference only on genuinely new entities.
    """

    GOLDEN_EXACT = "GOLDEN_EXACT"
    GOLDEN_VECTOR = "GOLDEN_VECTOR"
    JUDGE = "JUDGE"
    SINGLETON = "SINGLETON"
    ABSTAINED = "ABSTAINED"

    @property
    def used_inference(self) -> bool:
        return self is Decision.JUDGE

    @property
    def is_recall(self) -> bool:
        return self in {Decision.GOLDEN_EXACT, Decision.GOLDEN_VECTOR}


@dataclass(frozen=True)
class Mention:
    """One raw occurrence of an entity name in the input.

    ``weight`` carries the business magnitude behind the mention (spend,
    contract value, transaction count). It never influences resolution, only
    evaluation -- see :mod:`supplier_name_match.evaluation` for why an unweighted
    accuracy number is misleading when errors have unequal cost.
    """

    mention_id: str
    raw: str
    weight: float = 1.0
    context: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Resolution:
    """The workflow's answer for one mention, with its provenance."""

    mention_id: str
    raw: str
    normalized: str
    canonical: str
    confidence: float
    decision: Decision
    rationale: str = ""
    cluster_id: int | None = None
    evidence: dict[str, Any] = field(default_factory=dict)

    @property
    def needs_review(self) -> bool:
        return self.decision is Decision.ABSTAINED

    def with_canonical(self, canonical: str, *, confidence: float, rationale: str) -> "Resolution":
        return replace(self, canonical=canonical, confidence=confidence, rationale=rationale)


@dataclass(frozen=True)
class ReviewItem:
    """A mention the workflow declined to decide.

    Abstention is a first-class outcome, not a failure. A wrong high-confidence
    merge is far more expensive to unwind than an unresolved row, so the
    workflow routes uncertainty here instead of guessing.
    """

    mention_id: str
    raw: str
    normalized: str
    reason: str
    candidates: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class RunReport:
    """Per-run counters, including the ones that show the loop is closing."""

    mentions: int
    unique_normalized: int
    embeddings_computed: int
    judge_calls: int
    decisions: dict[str, int]
    promoted: int
    review_queue: int

    @property
    def deflection_rate(self) -> float:
        """Share of mentions answered from memory instead of inference.

        This is the number that should climb across runs. If it does not, the
        golden store is not actually accumulating reusable knowledge.
        """
        if self.mentions == 0:
            return 0.0
        recalled = sum(
            count
            for name, count in self.decisions.items()
            if Decision(name).is_recall
        )
        return recalled / self.mentions

    def summary(self) -> dict[str, Any]:
        return {
            "mentions": self.mentions,
            "unique_normalized": self.unique_normalized,
            "embeddings_computed": self.embeddings_computed,
            "judge_calls": self.judge_calls,
            "deflection_rate": round(self.deflection_rate, 4),
            "decisions": dict(sorted(self.decisions.items())),
            "promoted": self.promoted,
            "review_queue": self.review_queue,
        }
