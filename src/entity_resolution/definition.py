"""The injected domain contract.

The workflow runtime holds no opinion about what an entity is. Everything that
encodes domain meaning -- which tokens are noise, how aggressively to merge,
where the confidence bar sits -- lives in a ``ResolutionDefinition`` supplied
by the caller and versioned independently of the code.

This is the same split the workflow uses everywhere: the runtime owns
execution, the definition owns meaning.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum


class Depth(str, Enum):
    """How far up the corporate hierarchy a merge is allowed to travel.

    There is no globally correct answer. "ABB Power Electronics" and "ABB
    Group" are one entity to a spend-consolidation caller and two entities to a
    benchmarking caller. A workflow that hardcodes one of these is wrong for
    half its callers, so depth is a parameter, not a constant.
    """

    PARENT = "PARENT"
    OPERATING_UNIT = "OPERATING_UNIT"

    @property
    def instruction(self) -> str:
        if self is Depth.PARENT:
            return (
                "Merge divisions, regional entities and legal variants into the "
                "single parent company. Drop distinguishing descriptors."
            )
        return (
            "Merge only clerical and legal-form variants of the same operating "
            "unit. Keep descriptors that distinguish one division from another; "
            "do not roll a division up into its parent."
        )


@dataclass(frozen=True)
class ResolutionDefinition:
    """Domain meaning for one resolution workflow.

    Attributes:
        name: Stable identifier, recorded on every golden record written under
            this definition.
        version: Bump whenever any field changes. Recall is scoped by
            ``(name, version)`` so a definition change cannot silently inherit
            decisions made under different rules.
        noise_tokens: Tokens stripped during normalization -- legal forms,
            sector descriptors, geography. Data, not regex literals in code, so
            it can be extended per language or per client without a release.
        protected_tokens: Tokens never stripped even if they appear in
            ``noise_tokens``. Needed because one client's noise is another's
            brand ("Energy" is noise in "Schneider Energy" and the entire
            identity of "Energy Transfer").
        depth: Merge policy, see :class:`Depth`.
        cluster_threshold: Cosine similarity above which two names are
            candidates for the same entity. Deliberately loose -- clustering
            proposes, the judge disposes.
        recall_threshold: Cosine similarity to a golden centroid above which a
            mention is answered from memory with no inference. Deliberately
            tight, because a wrong recall is a silent error that never reaches
            a reviewer.
        promotion_threshold: Judge confidence at or above which a decision is
            written back into the golden store. Below it, the mention goes to
            the review queue instead.
        collision_threshold: Similarity above which a *newly proposed* entity
            name is treated as a possible duplicate of an entity already in the
            store. This guards the write path: it is what stops "PWC" being
            admitted as a second entity when "PricewaterhouseCoopers" is
            already there.
        max_cluster_members: Cap on names sent to the judge in one call.
    """

    name: str
    version: int = 1
    noise_tokens: frozenset[str] = frozenset()
    protected_tokens: frozenset[str] = frozenset()
    depth: Depth = Depth.PARENT
    cluster_threshold: float = 0.72
    recall_threshold: float = 0.93
    promotion_threshold: float = 0.75
    collision_threshold: float = 0.88
    max_cluster_members: int = 25
    metadata: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for label, value in (
            ("cluster_threshold", self.cluster_threshold),
            ("recall_threshold", self.recall_threshold),
            ("promotion_threshold", self.promotion_threshold),
            ("collision_threshold", self.collision_threshold),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{label} must be within [0.0, 1.0], got {value}")
        if self.recall_threshold < self.cluster_threshold:
            raise ValueError(
                "recall_threshold must be at least cluster_threshold: answering "
                "from memory has to be a stricter test than proposing a merge"
            )
        if self.max_cluster_members < 2:
            raise ValueError("max_cluster_members must be at least 2")

    @property
    def scope(self) -> str:
        """Recall scope. Golden records are only reused within their scope."""
        return f"{self.name}@v{self.version}"

    @property
    def fingerprint(self) -> str:
        """Content hash of every field that can change an outcome."""
        payload = {
            "name": self.name,
            "version": self.version,
            "noise_tokens": sorted(self.noise_tokens),
            "protected_tokens": sorted(self.protected_tokens),
            "depth": self.depth.value,
            "cluster_threshold": self.cluster_threshold,
            "recall_threshold": self.recall_threshold,
            "promotion_threshold": self.promotion_threshold,
            "collision_threshold": self.collision_threshold,
            "max_cluster_members": self.max_cluster_members,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()

    def is_noise(self, token: str) -> bool:
        lowered = token.casefold()
        if lowered in self.protected_tokens:
            return False
        return lowered in self.noise_tokens
