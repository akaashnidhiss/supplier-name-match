"""The run loop.

One run, in order:

1. Load the rows a reviewer has answered since the last run and write them
   into the golden store as verified truth.
2. Normalize every raw name.
3. Try to answer each name from the golden store. Exact alias first, then
   nearest centroid above the recall threshold.
4. Embed and cluster only what is left.
5. Send only ambiguous clusters to the judge.
6. Promote confident answers into the golden store; append the rest to the
   review file for a human.

Steps 1 and 6 are the loop. Everything between them is a normal pipeline.

Each step is a pure function of its input and the store, so the sequence here
is one way to run it, not the only way. In a queue-driven deployment the same
steps are separate workers reading and writing the same two pieces of shared
state -- the golden store and the review table.

The cost of a run is therefore proportional to how much is *new*, not to how
much is *submitted*. That is the entire point: the second run over overlapping
data is cheap, and the tenth is nearly free.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .cluster import cluster as build_clusters
from .corrections import Answer, load_answered, sync_queue
from .definition import ResolutionDefinition
from .embedding import CountingEmbedder, EmbeddingProvider, HashingEmbedder
from .golden import Collision, GoldenStore
from .judge import Judge, JudgeProvider
from .model import Decision, Mention, Resolution, ReviewItem, RunReport
from .normalize import Normalized, normalize_all


@dataclass
class IngestResult:
    """Outcome of admitting reviewed names into the store.

    ``accepted`` were written. ``collisions`` were not: each looks like an
    entity already on file, and goes back to a human rather than becoming a
    second, competing record for the same company.
    """

    accepted: int
    collisions: list[Collision] = field(default_factory=list)

    def as_review_items(self) -> list[ReviewItem]:
        return [
            ReviewItem(
                mention_id=f"collision::{item.proposed}",
                raw=item.proposed,
                normalized="",
                reason=item.reason,
                candidates=[item.existing, *item.existing_names[:5]],
            )
            for item in self.collisions
        ]


@dataclass
class WorkflowResult:
    resolutions: list[Resolution]
    review: list[ReviewItem]
    report: RunReport
    store: GoldenStore

    def canonical_for(self, raw: str) -> str | None:
        for item in self.resolutions:
            if item.raw == raw:
                return item.canonical
        return None


@dataclass
class Workflow:
    """Runs the loop. A judge provider is required; the embedder defaults
    to the offline hashing provider."""

    definition: ResolutionDefinition
    judge_provider: JudgeProvider
    store: GoldenStore = field(default_factory=GoldenStore)
    embedder: EmbeddingProvider | None = None

    def __post_init__(self) -> None:
        self._embedder = CountingEmbedder(self.embedder or HashingEmbedder())
        self._judge = Judge(provider=self.judge_provider, definition=self.definition)

    # ------------------------------------------------------------------ 1

    def apply_answers(self, answers: list[Answer]) -> IngestResult:
        """Admit reviewed names into the store, guarding the write path.

        Each answer names an entity. Before that entity is created, it is
        checked against the entities already on file. A close match is not
        admitted: it is returned as a collision for a human to settle, because
        two records for one company is the one failure this loop cannot detect
        on its own afterwards.

        Both the reviewed name and the entity name it points at are embedded and
        stored, so a later variant of either is recalled without inference.
        """
        if not answers:
            return IngestResult(accepted=0)

        texts = normalize_all(
            [item.raw for item in answers] + [item.canonical for item in answers],
            self.definition,
        )
        pairs = [(texts[item.raw].text, texts[item.canonical].text, item) for item in answers]
        vectors = self._embedder.embed([alias for alias, _, _ in pairs])
        canonical_vectors = dict(
            zip(
                [entity for _, entity, _ in pairs],
                self._embedder.embed([entity for _, entity, _ in pairs]),
            )
        )

        accepted = 0
        collisions: list[Collision] = []
        for (alias, entity_norm, item), vector in zip(pairs, vectors):
            collision = self.store.check_collision(
                item.canonical, entity_norm, canonical_vectors[entity_norm], self.definition
            )
            if collision is not None:
                collisions.append(collision)
                continue

            self.store.apply_review(
                item.raw,
                item.canonical,
                alias,
                vector,
                self.definition,
                note=f"reviewed by {item.reviewer or 'unknown'}",
            )
            if item.canonical.casefold() != item.raw.casefold():
                self.store.apply_review(
                    item.canonical,
                    item.canonical,
                    entity_norm,
                    canonical_vectors[entity_norm],
                    self.definition,
                    note="the entity name is itself a known name",
                )
            accepted += 1
        return IngestResult(accepted=accepted, collisions=collisions)

    # -------------------------------------------------------------- 2 - 6

    def run(self, mentions: list[Mention]) -> WorkflowResult:
        definition = self.definition
        normalized = normalize_all([m.raw for m in mentions], definition)

        by_raw: dict[str, list[Mention]] = {}
        for mention in mentions:
            by_raw.setdefault(mention.raw, []).append(mention)

        resolved: dict[str, tuple[str, float, Decision, str]] = {}
        review: list[ReviewItem] = []
        cluster_of: dict[str, int] = {}
        promoted = 0

        # Rung 1: exact recall on the raw name, case-insensitively. No vector
        # is needed, so a fully warm run never reaches the embedder.
        pending: list[str] = []
        for raw in sorted(by_raw):
            hit = self.store.recall(raw, None, None, definition)
            if hit is not None:
                resolved[raw] = (hit.canonical, hit.confidence, Decision.GOLDEN_EXACT, "known name")
            else:
                pending.append(raw)

        # Group what is left by normalized form. Normalization is for vector
        # space only: it decides what gets embedded together, never identity.
        forms: dict[str, list[str]] = {}
        for raw in pending:
            text = normalized[raw].text
            if not text:
                resolved[raw] = (raw, 0.0, Decision.ABSTAINED, "name normalized to nothing")
                review.append(
                    ReviewItem(
                        mention_id=by_raw[raw][0].mention_id,
                        raw=raw,
                        normalized="",
                        reason="nothing left after normalization",
                    )
                )
                continue
            forms.setdefault(text, []).append(raw)

        ordered_forms = sorted(forms)
        vectors = (
            dict(zip(ordered_forms, self._embedder.embed(ordered_forms)))
            if ordered_forms
            else {}
        )

        # Rung 2: vector recall against entity centroids.
        unmatched: dict[str, tuple[float, ...]] = {}
        for form in ordered_forms:
            hit = self.store.recall(forms[form][0], form, vectors[form], definition)
            if hit is None:
                unmatched[form] = vectors[form]
                continue
            for raw in forms[form]:
                resolved[raw] = (
                    hit.canonical,
                    hit.confidence,
                    Decision.GOLDEN_VECTOR,
                    f"matched entity centroid at {hit.similarity:.3f}",
                )
            # Record the raw spellings that got here by similarity, so the same
            # names are answered by the cheaper exact rung next time.
            self.store.promote(
                hit.canonical, forms[form], form, vectors[form], definition,
                confidence=hit.confidence, source="VECTOR_RECALL",
                note=f"recalled at {hit.similarity:.3f}",
            )
            promoted += 1

        # Cluster the remainder on normalized forms, then adjudicate the raw
        # names behind them. The judge sees the full name -- legal form,
        # descriptors and all -- because that is the evidence it needs.
        clusters = build_clusters(
            unmatched,
            threshold=definition.cluster_threshold,
            max_members=definition.max_cluster_members,
        )
        for group in clusters:
            raws = sorted({raw for form in group.members for raw in forms[form]})
            for raw in raws:
                cluster_of[raw] = group.cluster_id

            if len(raws) == 1:
                raw = raws[0]
                resolved[raw] = (
                    raw, 1.0, Decision.SINGLETON,
                    "no similar name in this batch or in memory",
                )
                self.store.promote(
                    raw, [raw], normalized[raw].text, unmatched[normalized[raw].text],
                    definition, confidence=1.0, source="SINGLETON",
                    note="stood alone; no candidate to merge with",
                )
                promoted += 1
                continue

            # Several distinct spellings, including any that merged purely
            # because normalization stripped what told them apart. That merge
            # is a proposal, not a decision, so it is adjudicated like any
            # other -- otherwise "Acme Energy Inc" and "Acme Solutions Ltd"
            # would silently become one entity.
            size = definition.max_cluster_members
            for start in range(0, len(raws), size):
                chunk = raws[start : start + size]
                promoted += self._adjudicate(
                    chunk, normalized, unmatched, by_raw, resolved, review, group.cluster_id
                )

        return self._assemble(mentions, normalized, by_raw, resolved, cluster_of, review, promoted)

    def _adjudicate(
        self, chunk, normalized, unmatched, by_raw, resolved, review, cluster_id
    ) -> int:
        definition = self.definition
        verdict = self._judge.adjudicate(chunk)
        promoted = 0

        for assignment in verdict.assignments:
            form = normalized[assignment.member].text
            if assignment.confidence >= definition.promotion_threshold:
                resolved[assignment.member] = (
                    assignment.canonical, assignment.confidence,
                    Decision.JUDGE, assignment.rationale,
                )
                self.store.promote(
                    assignment.canonical, [assignment.member], form, unmatched.get(form),
                    definition, confidence=assignment.confidence, note=assignment.rationale,
                )
                promoted += 1
            else:
                # Answer it for this run, but keep it out of memory where it
                # would bias every later run.
                resolved[assignment.member] = (
                    assignment.canonical, assignment.confidence, Decision.ABSTAINED,
                    f"below promotion threshold ({assignment.confidence:.2f})",
                )
                review.append(
                    ReviewItem(
                        mention_id=by_raw[assignment.member][0].mention_id,
                        raw=assignment.member,
                        normalized=form,
                        reason=f"low confidence ({assignment.confidence:.2f})",
                        candidates=list(chunk),
                    )
                )

        for member in verdict.abstained:
            resolved[member] = (member, 0.0, Decision.ABSTAINED, "judge declined to assign")
            review.append(
                ReviewItem(
                    mention_id=by_raw[member][0].mention_id,
                    raw=member,
                    normalized=normalized[member].text,
                    reason="judge declined to assign",
                    candidates=list(chunk),
                )
            )
        return promoted

    # ----------------------------------------------------------- internals

    def _assemble(
        self, mentions, normalized, by_raw, resolved, cluster_of, review, promoted
    ) -> WorkflowResult:
        resolutions: list[Resolution] = []
        counts: dict[str, int] = {}

        for mention in mentions:
            entity, confidence, decision, rationale = resolved.get(
                mention.raw, (mention.raw, 0.0, Decision.ABSTAINED, "not resolved")
            )
            counts[decision.value] = counts.get(decision.value, 0) + 1
            resolutions.append(
                Resolution(
                    mention_id=mention.mention_id,
                    raw=mention.raw,
                    normalized=normalized[mention.raw].text,
                    canonical=entity,
                    confidence=confidence,
                    decision=decision,
                    rationale=rationale,
                    cluster_id=cluster_of.get(mention.raw),
                    evidence={"dropped_tokens": list(normalized[mention.raw].dropped)},
                )
            )

        report = RunReport(
            mentions=len(mentions),
            unique_normalized=len({normalized[m.raw].text for m in mentions}),
            embeddings_computed=self._embedder.calls,
            judge_calls=self._judge.calls,
            decisions=counts,
            promoted=promoted,
            review_queue=len(review),
        )
        return WorkflowResult(resolutions, review, report, self.store)


def run_once(
    mentions: list[Mention],
    definition: ResolutionDefinition,
    judge_provider: JudgeProvider,
    *,
    store_path: str | Path,
    review_path: str | Path,
    embedder: EmbeddingProvider | None = None,
) -> tuple[WorkflowResult, int]:
    """One full cycle against files on disk.

    Load memory, admit answered review rows, resolve, save memory, append newly
    unresolved names to the review file. Returns the result and how many rows
    were added to the queue -- including any collisions the ingestion guard
    refused to admit.
    """
    workflow = Workflow(
        definition=definition,
        judge_provider=judge_provider,
        store=GoldenStore.load(store_path),
        embedder=embedder,
    )
    ingest = workflow.apply_answers(load_answered(review_path))
    result = workflow.run(mentions)
    result.store.save(store_path)
    added = sync_queue(review_path, result.review + ingest.as_review_items())
    return result, added
