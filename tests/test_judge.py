import json

import pytest

from entity_resolution import ResolutionDefinition, SchemaError, parse_verdict
from entity_resolution.judge import Judge
from tests.fakes import FakeJudge, ScriptedJudge

MEMBERS = ["acme", "acme corp"]


def payload(**overrides):
    item = {"member": "acme", "canonical": "acme", "confidence": 0.9, "rationale": "same"}
    item.update(overrides)
    return json.dumps({"assignments": [item]})


def test_canonical_must_come_from_the_input():
    """The guardrail against invention: selection only, never generation."""
    with pytest.raises(SchemaError, match="never invented"):
        parse_verdict(payload(canonical="Acme Corporation Inc"), MEMBERS)


def test_member_must_come_from_the_input():
    with pytest.raises(SchemaError, match="not one of the input names"):
        parse_verdict(payload(member="something else"), MEMBERS)


def test_duplicate_member_is_rejected():
    doubled = json.dumps(
        {"assignments": [json.loads(payload())["assignments"][0]] * 2}
    )
    with pytest.raises(SchemaError, match="assigned twice"):
        parse_verdict(doubled, MEMBERS)


def test_confidence_must_be_a_bounded_number():
    with pytest.raises(SchemaError, match="within"):
        parse_verdict(payload(confidence=4), MEMBERS)
    with pytest.raises(SchemaError, match="must be a number"):
        parse_verdict(payload(confidence="high"), MEMBERS)


def test_unmentioned_members_become_abstentions():
    verdict = parse_verdict(payload(), MEMBERS)
    assert verdict.abstained == ("acme corp",)


def test_fenced_json_is_tolerated_without_a_repair_round_trip():
    verdict = parse_verdict(f"```json\n{payload()}\n```", MEMBERS)
    assert verdict.assignments[0].canonical == "acme"


def test_repair_pass_feeds_the_exact_validator_error_back():
    definition = ResolutionDefinition(name="t")
    provider = ScriptedJudge([payload(canonical="invented name"), payload()])
    judge = Judge(provider=provider, definition=definition)

    verdict = judge.adjudicate(MEMBERS)

    assert verdict.repair_used
    assert judge.calls == 2
    assert "never invented" in provider.prompts[1]
    assert verdict.assignments[0].canonical == "acme"


def test_two_failures_abstain_rather_than_guess():
    definition = ResolutionDefinition(name="t")
    judge = Judge(provider=ScriptedJudge(["not json", "still not json"]), definition=definition)

    verdict = judge.adjudicate(MEMBERS)

    assert verdict.assignments == ()
    assert set(verdict.abstained) == set(MEMBERS)
    assert judge.abstentions == 1


def test_fake_judge_output_satisfies_the_schema():
    definition = ResolutionDefinition(name="t")
    raw = FakeJudge(definition).complete("", f'Candidate names:\n{json.dumps(MEMBERS)}\n\nReturn now.')
    verdict = parse_verdict(raw, MEMBERS)
    assert {item.member for item in verdict.assignments} == set(MEMBERS)
