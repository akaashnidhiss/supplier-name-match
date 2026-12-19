import json

import pytest

from supplier_name_match import JudgeResponse, ResolutionDefinition, SchemaError, parse_verdict
from supplier_name_match.judge import Judge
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
    """Bounds come from the Field constraint, not hand-written checks."""
    with pytest.raises(SchemaError, match="less than or equal to 1"):
        parse_verdict(payload(confidence=4), MEMBERS)
    with pytest.raises(SchemaError, match="greater than or equal to 0"):
        parse_verdict(payload(confidence=-0.5), MEMBERS)
    with pytest.raises(SchemaError, match="valid number"):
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


def test_schema_error_keeps_the_underlying_validation_error():
    """The repair prompt needs the structured errors, not just a string."""
    from pydantic import ValidationError

    try:
        parse_verdict(payload(confidence=9), MEMBERS)
    except SchemaError as error:
        assert isinstance(error.cause, ValidationError)
        assert error.cause.error_count() == 1
        assert error.cause.errors()[0]["loc"] == ("assignments", 0, "confidence")
    else:
        raise AssertionError("expected a SchemaError")


def test_extra_fields_do_not_cost_a_repair_round_trip():
    """A stray key means the model still answered. Do not spend a call on it."""
    verdict = parse_verdict(payload(notes="something the model added"), MEMBERS)
    assert verdict.assignments[0].member == "acme"


def test_missing_required_field_is_rejected():
    bad = json.dumps({"assignments": [{"member": "acme", "confidence": 0.9}]})
    with pytest.raises(SchemaError, match="canonical"):
        parse_verdict(bad, MEMBERS)


def test_the_response_model_is_usable_as_a_provider_response_format():
    """It has to serialise to a JSON schema for structured-output mode."""
    schema = JudgeResponse.model_json_schema()
    assert "assignments" in schema["properties"]
    fields = schema["$defs"]["AssignmentModel"]["properties"]
    assert {"member", "canonical", "confidence"} <= set(fields)


def test_shape_validation_still_runs_without_the_allowed_context():
    """A provider schema guarantees shape; only context guarantees semantics."""
    response = JudgeResponse.model_validate(json.loads(payload(canonical="invented")))
    assert response.assignments[0].canonical == "invented"

    with pytest.raises(SchemaError, match="never invented"):
        parse_verdict(payload(canonical="invented"), MEMBERS)
