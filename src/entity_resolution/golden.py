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
    """One entity and every input name that has resolved to it.

    Two separate things are kept, because they answer different questions.

    ``recorded_names`` are the names as they arrived -- raw, unstripped,
    matched case-insensitively. This is the identity index and the readable
    content of the store. It must be raw: normalization is lossy, and "Acme
    Energy Inc" and "Acme Solutions Ltd" both reduce to "acme". Keying identity
    on the reduced form would let an exact lookup confidently return the wrong
    entity, with nothing in the output to show why.

    ``vectors`` are embeddings of the *normalized* forms, used only for the
    fuzzy rung of recall and for the ingestion guard. Normalization earns its
    place in vector space, where stripping shared boilerplate is what makes the
    remaining distance meaningful. It has no business deciding identity.
    """

    canonical: str
    scope: str
    recorded_names: set[str] = field(default_factory=set)
    vectors: dict[str, Vector] = field(default_factory=dict)
    confidence: float = 0.0
    provenance: list[dict[str, Any]] = field(default_factory=list)

    @property
    def index(self) -> set[str]:
        """Case-insensitive lookup index over the recorded names."""
        return {name.casefold() for name in self.recorded_names}

    def knows(self, raw: str) -> bool:
        return raw.casefold() in self.index

    @property
    def centroid(self) -> Vector:
        return centroid([self.vectors[key] for key in sorted(self.vectors)])

    @property
    def verified_by_human(self) -> bool:
        """True once a reviewer has confirmed or corrected this record.

        Human-verified records are never downgraded by later model output.
        """
        return any(entry.get("source") == "REVIEW" for entry in self.provenance)

    def observe(
        self,
        raw_names: list[str],
        normalized: str,
        vector: Vector | None,
        *,
        confidence: float,
        source: str,
        note: str = "",
    ) -> None:
        """Record input names for this entity, plus the vector for their form."""
        for raw in raw_names:
            if raw and not self.knows(raw):
                self.recorded_names.add(raw)
        if normalized and vector is not None:
            self.vectors.setdefault(normalized, vector)

        if source == "REVIEW":
            self.confidence = 1.0
        elif not self.verified_by_human:
            self.confidence = max(self.confidence, confidence)
        self.provenance.append(
            {"names": sorted(raw_names), "source": source, "note": note}
        )

    def forget(self, raw: str) -> bool:
        """Detach one input name. Returns whether it was present."""
        match = next((name for name in self.recorded_names if name.casefold() == raw.casefold()), None)
        if match is None:
            return False
        self.recorded_names.discard(match)
        return True

    def to_json(self) -> dict[str, Any]:
        """Serialize as `entity name -> the names that resolved to it`.

        That mapping is the store's whole point and the first thing anyone
        opening the file wants to see, so it leads. Vectors are kept alongside
        for the fuzzy rung, not as the primary record.
        """
        return {
            "entity_name": self.canonical,
            "scope": self.scope,
            "recorded_names": sorted(self.recorded_names),
            "confidence": self.confidence,
            "verified_by_human": self.verified_by_human,
            "vectors": {key: list(self.vectors[key]) for key in sorted(self.vectors)},
            "provenance": self.provenance,
        }

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> "GoldenRecord":
        return cls(
            canonical=payload["entity_name"],
            scope=payload["scope"],
            recorded_names=set(payload.get("recorded_names", [])),
            vectors={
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
        raw: str,
        normalized: str | None,
        vector: Vector | None,
        definition: ResolutionDefinition,
    ) -> RecallHit | None:
        """Answer from memory, or return ``None`` to fall through.

        Two rungs, cheapest first. An exact match is on the raw name,
        case-insensitively, and needs no vector -- so a fully warm run never
        calls the embedder. Only misses are embedded and compared against
        entity centroids, at a much tighter threshold, because a wrong recall
        is a silent error no reviewer ever sees.
        """
        scope = definition.scope
        for record in self.records_in(scope):
            if record.knows(raw):
                return RecallHit(record.canonical, record.confidence, 1.0, exact=True)

        if vector is None or not normalized:
            return None

        best: RecallHit | None = None
        for record in self.records_in(scope):
            if not record.vectors:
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
            if not record.vectors:
                continue
            similarity = cosine(vector, record.centroid)
            if similarity < definition.collision_threshold:
                continue
            if best is None or similarity > best.similarity:
                best = Collision(
                    proposed=proposed_name,
                    existing=record.canonical,
                    similarity=similarity,
                    existing_names=sorted(record.vectors),
                )
        return best

    # ------------------------------------------------------------- writing

    def promote(
        self,
        entity_name: str,
        raw_names: list[str],
        normalized: str,
        vector: Vector | None,
        definition: ResolutionDefinition,
        *,
        confidence: float,
        source: str = "JUDGE",
        note: str = "",
    ) -> GoldenRecord:
        """Write one verified decision back into memory.

        Called only for decisions at or above ``promotion_threshold``. Anything
        less certain goes to the review file instead -- promoting a shaky merge
        would let one bad call propagate silently into every later run, which is
        the failure this design exists to prevent.
        """
        key = (definition.scope, entity_name)
        record = self._records.get(key)
        if record is None:
            record = GoldenRecord(canonical=entity_name, scope=definition.scope)
            self._records[key] = record
        record.observe(
            raw_names, normalized, vector, confidence=confidence, source=source, note=note
        )
        return record

    def apply_review(
        self,
        raw: str,
        entity_name: str,
        normalized: str,
        vector: Vector | None,
        definition: ResolutionDefinition,
        *,
        note: str = "reviewer correction",
    ) -> GoldenRecord:
        """Apply a human decision.

        Reviewer decisions outrank model output permanently: the name is
        detached from any entity that wrongly claimed it, and the receiving
        record is marked human-verified so later model output cannot move it.
        This is how manual effort compounds instead of evaporating at the end
        of a project.
        """
        for (scope, existing), record in list(self._records.items()):
            if scope != definition.scope or existing == entity_name:
                continue
            if record.forget(raw):
                record.provenance.append(
                    {"names": [raw], "source": "REVIEW", "note": "reassigned away"}
                )
        return self.promote(
            entity_name,
            [raw],
            normalized,
            vector,
            definition,
            confidence=1.0,
            source="REVIEW",
            note=note,
        )
