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
                alias,
                item.canonical,
                vector,
                self.definition,
                note=f"reviewed by {item.reviewer or 'unknown'}",
            )
            if entity_norm and entity_norm != alias:
                self.store.apply_review(
                    entity_norm,
                    item.canonical,
                    canonical_vectors[entity_norm],
                    self.definition,
                    note="entity name itself",
                )
            accepted += 1
        return IngestResult(accepted=accepted, collisions=collisions)

    # -------------------------------------------------------------- 2 - 6

    def run(self, mentions: list[Mention]) -> WorkflowResult:
        definition = self.definition
        normalized = normalize_all([m.raw for m in mentions], definition)

        # Work on unique normalized names. Duplicate rows are the common case
        # in spend data and there is no reason to pay for them twice.
        unique: dict[str, list[Mention]] = {}
        for mention in mentions:
            unique.setdefault(normalized[mention.raw].text, []).append(mention)

        resolved: dict[str, tuple[str, float, Decision, str]] = {}
        pending: list[str] = []

        # Step 3a: free exact-alias recall, before any embedding at all.
        for name in sorted(unique):
            if not name:
                continue
            hit = self.store.recall(name, None, definition)
            if hit is not None:
                resolved[name] = (hit.canonical, hit.confidence, Decision.GOLDEN_EXACT, "known alias")
            else:
                pending.append(name)

        # Step 4a: embed only what exact recall missed.
        vectors = dict(zip(pending, self._embedder.embed(pending))) if pending else {}

        # Step 3b: vector recall against golden centroids.
        still_pending: dict[str, tuple[float, ...]] = {}
        for name in pending:
            hit = self.store.recall(name, vectors[name], definition)
            if hit is not None:
                resolved[name] = (
                    hit.canonical,
                    hit.confidence,
                    Decision.GOLDEN_VECTOR,
                    f"matched golden centroid at {hit.similarity:.3f}",
                )
            else:
                still_pending[name] = vectors[name]

        # Steps 4b and 5: cluster the remainder, judge only real clusters.
        review: list[ReviewItem] = []
        cluster_of: dict[str, int] = {}
        promoted = 0

        clusters = build_clusters(
            still_pending,
            threshold=definition.cluster_threshold,
            max_members=definition.max_cluster_members,
        )
        for group in clusters:
            for member in group.members:
                cluster_of[member] = group.cluster_id

            if group.is_singleton:
                # Nothing to merge with, so the name is its own canonical. That
                # is still a decision worth remembering: most names in real data
                # are singletons, and without promoting them every later run
                # re-embeds the entire corpus to reach the same answer.
                name = group.members[0]
                display = self._display(name, unique, normalized)
                resolved[name] = (
                    display,
                    1.0,
                    Decision.SINGLETON,
                    "no similar name in this batch or in memory",
                )
                self.store.promote(
                    display,
                    name,
                    still_pending[name],
                    definition,
                    confidence=1.0,
                    source="SINGLETON",
                    note="stood alone; no candidate to merge with",
                )
                promoted += 1
                continue

            verdict = self._judge.adjudicate(group.members)
            for assignment in verdict.assignments:
                display = self._display(assignment.canonical, unique, normalized)
                if assignment.confidence >= definition.promotion_threshold:
                    resolved[assignment.member] = (
                        display,
                        assignment.confidence,
                        Decision.JUDGE,
                        assignment.rationale,
                    )
                    self.store.promote(
                        display,
                        assignment.member,
                        still_pending[assignment.member],
                        definition,
                        confidence=assignment.confidence,
                        note=assignment.rationale,
                    )
                    promoted += 1
                else:
                    # Below the bar. Answer it for this run, but do not let it
                    # into memory where it would bias every later run.
                    resolved[assignment.member] = (
                        display,
                        assignment.confidence,
                        Decision.ABSTAINED,
                        f"below promotion threshold ({assignment.confidence:.2f})",
                    )
                    review.append(
                        ReviewItem(
                            mention_id=unique[assignment.member][0].mention_id,
                            raw=unique[assignment.member][0].raw,
                            normalized=assignment.member,
                            reason=f"low confidence ({assignment.confidence:.2f})",
                            candidates=list(group.members),
                        )
                    )
            for member in verdict.abstained:
                resolved[member] = (
                    self._display(member, unique, normalized),
                    0.0,
                    Decision.ABSTAINED,
                    "judge declined to assign",
                )
                review.append(
                    ReviewItem(
                        mention_id=unique[member][0].mention_id,
                        raw=unique[member][0].raw,
                        normalized=member,
                        reason="judge declined to assign",
                        candidates=list(group.members),
                    )
                )

        return self._assemble(mentions, normalized, unique, resolved, cluster_of, review, promoted)

    # ----------------------------------------------------------- internals

    @staticmethod
    def _display(
        normalized_name: str,
        unique: dict[str, list[Mention]],
        normalized: dict[str, "Normalized"],
    ) -> str:
        """Choose the readable name that represents an entity.

        Several raw spellings collapse to one normalized name, and one of them
        has to be the label a consultant sees. Picking the shortest is wrong --
        it reliably selects things like "CHEVRON U.S.A. INC." over "Chevron
        Products Company". So the preference order is:

        1. the most frequent spelling, which is the house spelling;
        2. not SHOUTED, since all-caps is an artifact of the source system;
        3. the fewest stripped noise tokens, which is the least cluttered name;
        4. shortest, then lexical, so the choice is stable across runs.
        """
        mentions = unique.get(normalized_name)
        if not mentions:
            return normalized_name

        counts: dict[str, int] = {}
        for mention in mentions:
            counts[mention.raw] = counts.get(mention.raw, 0) + 1

        def rank(raw: str) -> tuple:
            letters = [character for character in raw if character.isalpha()]
            shouted = bool(letters) and all(character.isupper() for character in letters)
            noise = len(normalized[raw].dropped) if raw in normalized else 0
            return (-counts[raw], shouted, noise, len(raw), raw)

        return min(sorted(counts), key=rank)

    def _assemble(
        self,
        mentions: list[Mention],
        normalized,
        unique,
        resolved,
        cluster_of,
        review: list[ReviewItem],
        promoted: int,
    ) -> WorkflowResult:
        resolutions: list[Resolution] = []
        counts: dict[str, int] = {}

        for mention in mentions:
            name = normalized[mention.raw].text
            canonical, confidence, decision, rationale = resolved.get(
                name, (mention.raw, 0.0, Decision.ABSTAINED, "name normalized to nothing")
            )
            counts[decision.value] = counts.get(decision.value, 0) + 1
            resolutions.append(
                Resolution(
                    mention_id=mention.mention_id,
                    raw=mention.raw,
                    normalized=name,
                    canonical=canonical,
                    confidence=confidence,
                    decision=decision,
                    rationale=rationale,
                    cluster_id=cluster_of.get(name),
                    evidence={"dropped_tokens": list(normalized[mention.raw].dropped)},
                )
            )

        report = RunReport(
            mentions=len(mentions),
            unique_normalized=len(unique),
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
