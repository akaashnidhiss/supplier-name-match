"""Identity is keyed on the raw name, never on the normalized form.

Normalization is lossy by design -- it exists to strip what is shared so the
remaining vector distance means something. That makes it the wrong key for
identity: several genuinely different companies reduce to the same string.
"""

from __future__ import annotations

from supplier_name_match import GoldenStore, HashingEmbedder, Mention, Workflow, normalize
from supplier_name_match.definitions.supplier import supplier_definition
from tests.fakes import FakeJudge


def test_different_companies_can_share_a_normalized_form():
    """The premise. If this stops being true the rest is unnecessary."""
    definition = supplier_definition()
    assert normalize("Acme Energy Inc", definition).text == "acme"
    assert normalize("Acme Solutions Ltd", definition).text == "acme"


def test_exact_recall_does_not_fire_across_that_collision():
    """The bug this design avoids: a confident lookup returning another company."""
    definition = supplier_definition()
    store = GoldenStore()
    vector = HashingEmbedder().embed(["acme"])[0]
    store.promote("Acme Energy Inc", ["Acme Energy Inc"], "acme", vector,
                  definition, confidence=1.0)

    hit = store.recall("Acme Solutions Ltd", None, None, definition)
    assert hit is None


def test_exact_recall_is_case_insensitive_but_not_lossy():
    definition = supplier_definition()
    store = GoldenStore()
    vector = HashingEmbedder().embed(["acme"])[0]
    store.promote("Acme Energy Inc", ["Acme Energy Inc"], "acme", vector,
                  definition, confidence=1.0)

    assert store.recall("ACME ENERGY INC", None, None, definition) is not None
    assert store.recall("acme energy inc", None, None, definition) is not None
    assert store.recall("Acme Energy", None, None, definition) is None


def test_digit_bearing_names_keep_their_digits():
    """"3M" and "123 Consulting" must not reduce to the same empty-ish key."""
    definition = supplier_definition()
    assert normalize("3M Company", definition).text == "3m"
    assert normalize("123 Consulting Group", definition).text == "123 consulting"
    assert normalize("3M Company", definition).text != normalize("123 Consulting Group", definition).text


def test_recorded_names_are_stored_raw_not_normalized():
    definition = supplier_definition()
    workflow = Workflow(
        definition=definition, judge_provider=FakeJudge(definition), store=GoldenStore()
    )
    workflow.run([
        Mention("M1", "Schneider Electric SE"),
        Mention("M2", "SCHNEIDER ELECTRIC INDUSTRIES SAS"),
    ])

    record = workflow.store.records_in(definition.scope)[0]
    assert record.recorded_names == {
        "Schneider Electric SE",
        "SCHNEIDER ELECTRIC INDUSTRIES SAS",
    }
    assert "schneider electric" not in record.recorded_names


def test_a_merge_caused_only_by_normalization_still_reaches_the_judge():
    """Normalization proposes; it never decides on its own."""
    definition = supplier_definition()
    judge = FakeJudge(definition)
    workflow = Workflow(definition=definition, judge_provider=judge, store=GoldenStore())

    result = workflow.run([
        Mention("M1", "Acme Energy Inc"),
        Mention("M2", "Acme Solutions Ltd"),
    ])

    # Both reduce to "acme", so nothing in the vectors distinguishes them.
    # The decision is still put to the judge rather than taken silently.
    assert result.report.judge_calls == 1
    assert result.report.decisions.get("SINGLETON") is None
