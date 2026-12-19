"""The ingestion guard: stopping one company becoming two entities."""

from __future__ import annotations

from supplier_name_match import GoldenStore, HashingEmbedder, Mention, Workflow
from supplier_name_match.corrections import Answer
from supplier_name_match.definitions.supplier import supplier_definition
from tests.fakes import FakeJudge


def build(definition):
    return Workflow(
        definition=definition,
        judge_provider=FakeJudge(definition),
        store=GoldenStore(),
    )


def test_a_genuinely_new_entity_is_admitted():
    definition = supplier_definition()
    workflow = build(definition)

    result = workflow.apply_answers([Answer(raw="Wolseley UK Ltd", canonical="Ferguson plc")])

    assert result.accepted == 1
    assert result.collisions == []


def test_a_near_duplicate_entity_is_refused_and_queued():
    """The failure this exists to prevent: two records for one company."""
    definition = supplier_definition()
    workflow = build(definition)
    workflow.apply_answers([Answer(raw="Schneider Electric SE", canonical="Schneider Electric")])

    result = workflow.apply_answers(
        [Answer(raw="Schneider Electric Solutions", canonical="Schneider Electrics")]
    )

    assert result.accepted == 0
    assert len(result.collisions) == 1
    collision = result.collisions[0]
    assert collision.existing == "Schneider Electric"
    assert "confirm they are distinct" in collision.reason


def test_a_refused_name_reaches_a_human_rather_than_disappearing():
    definition = supplier_definition()
    workflow = build(definition)
    workflow.apply_answers([Answer(raw="Schneider Electric SE", canonical="Schneider Electric")])

    result = workflow.apply_answers(
        [Answer(raw="Schneider Electric Systems", canonical="Schneider Electrics")]
    )
    items = result.as_review_items()

    assert len(items) == 1
    assert items[0].raw == "Schneider Electrics"
    assert "Schneider Electric" in items[0].candidates


def test_adding_an_alias_to_an_existing_entity_is_not_a_collision():
    """Re-validating into an entity that already exists must stay cheap."""
    definition = supplier_definition()
    workflow = build(definition)
    workflow.apply_answers([Answer(raw="Chevron Products Company", canonical="Chevron")])

    result = workflow.apply_answers([Answer(raw="Chevron Energy Solutions", canonical="Chevron")])

    assert result.accepted == 1
    assert result.collisions == []


def test_the_guard_runs_before_resolution_not_after():
    """A refused entity must never appear in the store."""
    definition = supplier_definition()
    workflow = build(definition)
    workflow.apply_answers([Answer(raw="Schneider Electric SE", canonical="Schneider Electric")])
    workflow.apply_answers([Answer(raw="Schneider Electric Ltd", canonical="Schneider Electrics")])

    names = {record.canonical for record in workflow.store.records_in(definition.scope)}
    assert "Schneider Electrics" not in names


def test_threshold_governs_how_aggressive_the_guard_is():
    strict = supplier_definition()
    permissive = supplier_definition().__class__(
        **{**strict.__dict__, "collision_threshold": 0.999}
    )

    guarded = build(strict)
    guarded.apply_answers([Answer(raw="Schneider Electric SE", canonical="Schneider Electric")])
    assert guarded.apply_answers(
        [Answer(raw="Schneider Electric Ltd", canonical="Schneider Electrics")]
    ).collisions

    loose = build(permissive)
    loose.apply_answers([Answer(raw="Schneider Electric SE", canonical="Schneider Electric")])
    assert not loose.apply_answers(
        [Answer(raw="Schneider Electric Ltd", canonical="Schneider Electrics")]
    ).collisions


def test_lexically_distant_duplicates_need_a_semantic_embedder():
    """An honest limit of the offline provider, pinned so it cannot surprise.

    "PWC" and "PricewaterhouseCoopers" are the same firm, but they share almost
    no character n-grams, so the hashing embedder rates them as unrelated and
    the guard lets both in. A semantic embedding model closes this gap; the
    guard logic does not change.
    """
    definition = supplier_definition()
    workflow = Workflow(
        definition=definition,
        judge_provider=FakeJudge(definition),
        store=GoldenStore(),
        embedder=HashingEmbedder(),
    )
    workflow.apply_answers([Answer(raw="PWC LLP", canonical="PWC")])

    result = workflow.apply_answers(
        [Answer(raw="Pricewaterhousecoopers LLP", canonical="PricewaterhouseCoopers")]
    )
    assert result.collisions == []
