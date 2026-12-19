"""The tests that matter: does the loop actually close?"""

from __future__ import annotations

import csv

from supplier_name_match import Decision, GoldenStore, Mention, Workflow, load_answered, run_once
from supplier_name_match.corrections import sync_queue
from supplier_name_match.definitions.supplier import supplier_definition
from tests.fakes import FakeJudge

RAW = [
    "Schneider Electric SE",
    "Schneider Electric Solutions Ltd",
    "SCHNEIDER ELECTRIC INDUSTRIES SAS",
    "Schneider Electric Systems USA",
    "Chevron Products Company",
    "Chevron Energy Solutions LLC",
    "Chevron Phillips Chemical",
    "Acme Industrial Supply Co",
]


def mentions(names=RAW) -> list[Mention]:
    return [Mention(mention_id=f"M{i:03d}", raw=name) for i, name in enumerate(names, 1)]


def paths(tmp_path):
    return {
        "store_path": tmp_path / "golden_store.json",
        "review_path": tmp_path / "review.csv",
    }


def test_second_run_spends_no_inference(tmp_path):
    """The whole premise: a warm run answers from memory."""
    definition = supplier_definition()
    judge = FakeJudge(definition)

    first, _ = run_once(mentions(), definition, judge, **paths(tmp_path))
    second, _ = run_once(mentions(), definition, judge, **paths(tmp_path))

    assert first.report.judge_calls > 0
    assert second.report.judge_calls == 0
    assert second.report.deflection_rate > first.report.deflection_rate
    assert all(item.decision.is_recall for item in second.resolutions)


def test_warm_run_agrees_with_the_run_that_taught_it(tmp_path):
    """Recall must not quietly change an answer."""
    definition = supplier_definition()
    judge = FakeJudge(definition)

    first, _ = run_once(mentions(), definition, judge, **paths(tmp_path))
    second, _ = run_once(mentions(), definition, judge, **paths(tmp_path))

    before = {item.raw: item.canonical for item in first.resolutions}
    after = {item.raw: item.canonical for item in second.resolutions}
    assert before == after


def test_exact_recall_needs_no_embedding(tmp_path):
    definition = supplier_definition()
    judge = FakeJudge(definition)
    run_once(mentions(), definition, judge, **paths(tmp_path))

    second, _ = run_once(mentions(), definition, judge, **paths(tmp_path))
    assert second.report.embeddings_computed == 0


def test_an_answered_review_row_becomes_truth_on_the_next_run(tmp_path):
    """A human answer must survive into later runs and outrank the model."""
    definition = supplier_definition()
    judge = FakeJudge(definition)
    store_path, review_path = tmp_path / "s.json", tmp_path / "review.csv"

    unknown = [Mention(mention_id="M1", raw="Wolseley UK Ltd")]
    run_once(unknown, definition, judge, store_path=store_path, review_path=review_path)

    # A reviewer answers the row by filling in the canonical column.
    sync_queue(
        review_path,
        [
            type("R", (), {
                "mention_id": "M1", "raw": "Wolseley UK Ltd",
                "normalized": "wolseley", "reason": "manual", "candidates": [],
            })()
        ],
    )
    rows = list(csv.DictReader(review_path.open(newline="", encoding="utf-8")))
    with review_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            row["canonical"] = "Ferguson plc"
            row["reviewer"] = "sme@example.com"
            writer.writerow(row)

    assert load_answered(review_path) != []

    result, _ = run_once(unknown, definition, judge, store_path=store_path, review_path=review_path)
    answer = result.resolutions[0]
    assert answer.canonical == "Ferguson plc"
    assert answer.decision is Decision.GOLDEN_EXACT

    record = [r for r in GoldenStore.load(store_path).records_in(definition.scope)
              if r.canonical == "Ferguson plc"][0]
    assert record.verified_by_human
    assert record.confidence == 1.0


def test_a_human_answer_is_not_overwritten_by_the_model(tmp_path):
    definition = supplier_definition()
    store = GoldenStore()
    workflow = Workflow(definition=definition, judge_provider=FakeJudge(definition), store=store)

    from supplier_name_match.corrections import Answer

    workflow.apply_answers([Answer(raw="Acme Corp", canonical="Acme Group", reviewer="sme")])
    workflow.run(mentions(["Acme Corp", "Acme Corporation"]))

    record = [r for r in store.records_in(definition.scope) if r.canonical == "Acme Group"][0]
    assert record.confidence == 1.0
    assert record.verified_by_human


def test_a_name_already_in_the_review_file_is_not_queued_twice(tmp_path):
    definition = supplier_definition()
    judge = FakeJudge(definition)
    store_path, review_path = tmp_path / "s.json", tmp_path / "review.csv"

    rows = mentions(["Ambiguous Holdings AG", "Ambiguous Holding A G"])
    _, first_added = run_once(rows, definition, judge, store_path=store_path, review_path=review_path)
    _, second_added = run_once(rows, definition, judge, store_path=store_path, review_path=review_path)
    assert second_added == 0


def test_definition_version_bump_starts_a_fresh_scope(tmp_path):
    """Changing the rules must not inherit answers made under the old ones."""
    judge_definition = supplier_definition()
    judge = FakeJudge(judge_definition)
    store_path, review_path = tmp_path / "s.json", tmp_path / "review.csv"

    run_once(mentions(), supplier_definition(version=1), judge,
             store_path=store_path, review_path=review_path)
    bumped, _ = run_once(mentions(), supplier_definition(version=2), judge,
                         store_path=store_path, review_path=review_path)

    assert bumped.report.deflection_rate == 0.0
    assert bumped.report.embeddings_computed > 0
