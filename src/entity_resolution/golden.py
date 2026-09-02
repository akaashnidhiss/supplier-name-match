"""The golden store: durable, compounding entity memory.

This is the component that makes the workflow a loop rather than a pipeline.
Every run consults it before spending anything, and every sufficiently
confident decision is written back into it. A deployment therefore gets
cheaper and more consistent the longer it runs, and two runs over overlapping
data cannot disagree with each other.

Recall is a deliberate two-rung ladder, cheapest first:

1. **Exact** -- the normalized form is already a known alias. Free, and exact
   by construction.
2. **Vector** -- the normalized form is within ``recall_threshold`` of a record
   centroid. Cheap, and gated much more tightly than clustering, because a
   wrong recall is a silent error that no reviewer ever sees.

Anything the ladder cannot answer falls through to clustering and the judge.

Records are scoped by ``definition.scope``. A definition version bump starts a
fresh scope rather than inheriting decisions taken under different rules --
changing the merge depth or the noise list changes what "correct" means, so
silently reusing old answers would be a correctness bug, not an optimization.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .definition import ResolutionDefinition
from .embedding import Vector, centroid, cosine

SCHEMA_VERSION = 2


@dataclass
class GoldenRecord:
    """One canonical entity and every alias that has resolved to it.

    Aliases and their vectors are held in a single mapping rather than two
    parallel collections. Keeping them together makes it structurally
    impossible for a removal to detach the wrong vector -- a class of bug that
    is invisible until recall starts returning subtly wrong neighbours.
    """

    canonical: str
    scope: str
    alias_vectors: dict[str, Vector] = field(default_factory=dict)
    confidence: float = 0.0
    provenance: list[dict[str, Any]] = field(default_factory=list)

    @property
    def aliases(self) -> set[str]:
        return set(self.alias_vectors)

    @property
    def centroid(self) -> Vector:
        return centroid([self.alias_vectors[key] for key in sorted(self.alias_vectors)])

    @property
    def verified_by_human(self) -> bool:
        """True once a reviewer has confirmed or corrected this record.

        Human-verified records are never downgraded by later model output.
        """
        return any(entry.get("source") == "REVIEW" for entry in self.provenance)

    def observe(
        self,
        alias: str,
        vector: Vector,
        *,
        confidence: float,
        source: str,
        note: str = "",
    ) -> None:
        """Record one more alias for this entity."""
        if alias:
            self.alias_vectors.setdefault(alias, vector)
        if source == "REVIEW":
            self.confidence = 1.0
        elif not self.verified_by_human:
            self.confidence = max(self.confidence, confidence)
        self.provenance.append({"alias": alias, "source": source, "note": note})

    def forget(self, alias: str) -> bool:
        """Detach an alias. Returns whether it was present."""
        return self.alias_vectors.pop(alias, None) is not None

    def to_json(self) -> dict[str, Any]:
        """Serialize as `entity name -> recorded names`.

        That mapping is the store's whole point and the first thing anyone
        opening the file wants to see, so it leads. Vectors are kept alongside
        for the fuzzy rung of recall, not as the primary record.
        """
        return {
            "entity_name": self.canonical,
            "scope": self.scope,
            "recorded_names": sorted(self.alias_vectors),
            "confidence": self.confidence,
            "verified_by_human": self.verified_by_human,
            "vectors": {
                key: list(self.alias_vectors[key]) for key in sorted(self.alias_vectors)
            },
            "provenance": self.provenance,
        }

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> "GoldenRecord":
        return cls(
            canonical=payload["entity_name"],
            scope=payload["scope"],
            alias_vectors={
                key: tuple(value) for key, value in (payload.get("vectors") or {}).items()
            },
            confidence=float(payload.get("confidence", 0.0)),
            provenance=list(payload.get("provenance", [])),
        )


@dataclass(frozen=True)
class Collision:
    """A proposed entity name that looks like an entity already on file."""

    proposed: str
    existing: str
    similarity: float
    existing_names: list[str] = field(default_factory=list)

    @property
    def reason(self) -> str:
        return (
            f"proposed entity {self.proposed!r} resembles existing entity "
            f"{self.existing!r} at {self.similarity:.3f}; confirm they are "
            "distinct before admitting a second entity"
        )


@dataclass(frozen=True)
class RecallHit:
    canonical: str
    confidence: float
    similarity: float
    exact: bool


class GoldenStore:
    """A JSON-backed store of canonical entities.

    JSON on disk keeps the repository dependency-free and the state readable --
    a reader can open the file and see exactly what the system learned. A real
    deployment swaps this for the same interface over Postgres or a vector
    index; the four methods the workflow calls are ``recall``, ``promote``,
    ``apply_review`` and ``save``.
    """

    def __init__(self, records: list[GoldenRecord] | None = None) -> None:
        self._records: dict[tuple[str, str], GoldenRecord] = {}
        for record in records or []:
            self._records[(record.scope, record.canonical)] = record

    # ------------------------------------------------------------------ io

    @classmethod
    def load(cls, path: str | Path) -> "GoldenStore":
        """Load a store, tolerating a missing file so a first run just works."""
        target = Path(path)
        if not target.exists():
            return cls()
        payload = json.loads(target.read_text(encoding="utf-8"))
        found = int(payload.get("schema_version", 0))
        if found != SCHEMA_VERSION:
            raise ValueError(
                f"golden store at {target} has schema_version {found}, "
                f"expected {SCHEMA_VERSION}; migrate it before running"
            )
        return cls([GoldenRecord.from_json(item) for item in payload.get("entities", [])])

    def save(self, path: str | Path) -> None:
        """Write the store out atomically.

        The temp-file-then-replace dance matters: a run interrupted midway
        through a direct write would leave truncated JSON, and the next run
        would fail to load any memory at all.
        """
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": SCHEMA_VERSION,
            "entities": [record.to_json() for record in self.sorted_records()],
        }
        temp = target.with_suffix(target.suffix + ".tmp")
        temp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        temp.replace(target)

    def sorted_records(self) -> list[GoldenRecord]:
        return [self._records[key] for key in sorted(self._records)]

    def records_in(self, scope: str) -> list[GoldenRecord]:
        return [record for record in self.sorted_records() if record.scope == scope]

    def __len__(self) -> int:
        return len(self._records)

    # -------------------------------------------------------------- recall

    def recall(
        self,
        normalized: str,
        vector: Vector | None,
        definition: ResolutionDefinition,
    ) -> RecallHit | None:
        """Answer from memory, or return ``None`` to fall through.

        Exact alias matches are tried first and never require a vector, so a
        fully warm run can skip embedding entirely.
        """
        scope = definition.scope
        for record in self.records_in(scope):
            if normalized in record.aliases:
                return RecallHit(record.canonical, record.confidence, 1.0, exact=True)

        if vector is None:
            return None

        best: RecallHit | None = None
        for record in self.records_in(scope):
            if not record.alias_vectors:
                continue
            similarity = cosine(vector, record.centroid)
            if similarity < definition.recall_threshold:
                continue
            if best is None or similarity > best.similarity:
                best = RecallHit(
                    record.canonical,
                    min(record.confidence, similarity),
                    similarity,
                    exact=False,
                )
        return best

    # ----------------------------------------------------- ingestion guard

    def check_collision(
        self,
        proposed_name: str,
        proposed_normalized: str,
        vector: Vector,
        definition: ResolutionDefinition,
    ) -> "Collision | None":
        """Check a newly proposed entity name against entities already known.

        This runs when someone validates a name into the store -- a reviewer
        confirming a decision, or a client uploading their own validated list.
        Recall answers "which entity is this name?"; this answers the opposite
        question, "is this "new" entity actually one we already have?"

        Without it the loop can learn a contradiction. A reviewer who has never
        seen the existing record validates "PWC" as an entity, and the store now
        holds both "PWC" and "PricewaterhouseCoopers" as separate entities, each
        accumulating aliases, each producing a different answer for the same
        supplier. Nothing downstream can tell which is right.

        Returns ``None`` when the name is safely new. Otherwise returns the
        entity it appears to duplicate, for a human to confirm or reject.
        """
        scope = definition.scope
        for record in self.records_in(scope):
            if record.canonical == proposed_name:
                return None  # already the same entity; nothing to reconcile

        best: Collision | None = None
        for record in self.records_in(scope):
            if not record.alias_vectors:
                continue
            similarity = cosine(vector, record.centroid)
            if similarity < definition.collision_threshold:
                continue
            if best is None or similarity > best.similarity:
                best = Collision(
                    proposed=proposed_name,
                    existing=record.canonical,
                    similarity=similarity,
                    existing_names=sorted(record.alias_vectors),
                )
        return best

    # ------------------------------------------------------------- writing

    def promote(
        self,
        canonical: str,
        alias: str,
        vector: Vector,
        definition: ResolutionDefinition,
        *,
        confidence: float,
        source: str = "JUDGE",
        note: str = "",
    ) -> GoldenRecord:
        """Write one verified decision back into memory.

        Called only for decisions at or above ``promotion_threshold``. Anything
        less certain goes to the review queue instead -- promoting a shaky
        merge would let one bad call propagate silently into every later run,
        which is the failure mode this whole design exists to prevent.
        """
        key = (definition.scope, canonical)
        record = self._records.get(key)
        if record is None:
            record = GoldenRecord(canonical=canonical, scope=definition.scope)
            self._records[key] = record
        record.observe(alias, vector, confidence=confidence, source=source, note=note)
        return record

    def apply_review(
        self,
        alias: str,
        canonical: str,
        vector: Vector,
        definition: ResolutionDefinition,
        *,
        note: str = "reviewer correction",
    ) -> GoldenRecord:
        """Apply a human correction.

        Reviewer decisions outrank model output permanently: the alias is
        detached from any record that wrongly claimed it, and the receiving
        record is marked human-verified so later model output cannot move it.
        This is how manual effort compounds instead of evaporating at the end
        of a project.
        """
        for (scope, existing_canonical), record in list(self._records.items()):
            if scope != definition.scope or existing_canonical == canonical:
                continue
            if record.forget(alias):
                record.provenance.append(
                    {"alias": alias, "source": "REVIEW", "note": "reassigned away"}
                )
        return self.promote(
            canonical,
            alias,
            vector,
            definition,
            confidence=1.0,
            source="REVIEW",
            note=note,
        )
