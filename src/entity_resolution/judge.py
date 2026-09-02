"""Adjudication: turning a proposed cluster into canonical assignments.

The judge is the only stage that costs inference, so it is the only stage the
rest of the design works to avoid. It runs on what recall could not answer and
clustering could not trivially settle.

Two invariants make its output safe to write into durable memory:

**Constrained output.** A canonical name must be one of the cluster members.
The judge selects; it does not invent. That turns hallucination from a semantic
problem into a validation error the runtime catches mechanically.

**Abstention is allowed.** The judge may decline a member. Declining costs one
review row; a confident wrong merge costs a record every later run inherits, so
the asymmetry is priced into the prompt and the schema.

Validation is a three-pass ladder, each pass cheaper than the error it prevents:

1. Parse the response into the Pydantic model.
2. On failure, send the *exact* ``ValidationError`` back with the malformed
   payload for one repair attempt. Most real failures are shape errors -- a
   renamed field, a string where a float belongs, a canonical that is not in
   the input -- and naming the specific violation fixes them far more reliably
   than re-issuing the original prompt.
3. On a second failure, abstain for the whole cluster and route it to review.
   The workflow never falls back to a guess.

**Why a validator and not just a JSON schema.** A provider's structured-output
mode guarantees *shape*: the right keys, the right types. It cannot express
"``canonical`` must be one of the names I sent you", because that constraint
depends on the request, not on the type. So the wire schema is enforced by the
provider where available, and the semantic constraints are enforced here in
``model_validator``. Both run; they catch different things.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from pydantic_core import PydanticCustomError

from .definition import ResolutionDefinition


class SchemaError(ValueError):
    """A judge response that does not satisfy the output contract.

    Wraps :class:`pydantic.ValidationError` so callers depend on one exception
    type, while keeping the underlying error available for the repair prompt.
    """

    def __init__(self, message: str, *, cause: ValidationError | None = None) -> None:
        super().__init__(message)
        self.cause = cause

    @classmethod
    def from_validation_error(cls, error: ValidationError) -> "SchemaError":
        lines = []
        for item in error.errors():
            location = ".".join(str(part) for part in item["loc"]) or "(root)"
            lines.append(f"{location}: {item['msg']}")
        return cls("; ".join(lines), cause=error)


class AssignmentModel(BaseModel):
    """One member of a cluster, assigned to an entity.

    ``extra="ignore"`` on purpose. A model that adds a stray field has still
    answered the question, and burning a repair round-trip on it would be
    pedantry. What is *required* is enforced strictly.
    """

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    member: str = Field(min_length=1)
    canonical: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = ""


class JudgeResponse(BaseModel):
    """The wire contract, plus the constraints a JSON schema cannot express.

    Validate with a context carrying the names that were sent:

        JudgeResponse.model_validate(data, context={"allowed": set(members)})

    Without that context the structural rules still run, but the
    selection-not-invention guarantee does not. That is why
    :func:`parse_verdict` always supplies it.
    """

    model_config = ConfigDict(extra="ignore")

    assignments: list[AssignmentModel]

    @model_validator(mode="after")
    def _constrain_to_the_input(self, info):
        allowed = (info.context or {}).get("allowed")
        if allowed is None:
            return self

        seen: set[str] = set()
        for index, item in enumerate(self.assignments):
            if item.member not in allowed:
                raise PydanticCustomError(
                    "not_an_input_name",
                    "assignments.{index}.member {name} is not one of the input names",
                    {"index": index, "name": repr(item.member)},
                )
            if item.canonical not in allowed:
                raise PydanticCustomError(
                    "invented_canonical",
                    "assignments.{index}.canonical {name} is not one of the input "
                    "names; canonical must be selected from the input, never invented",
                    {"index": index, "name": repr(item.canonical)},
                )
            if item.member in seen:
                raise PydanticCustomError(
                    "duplicate_member",
                    "assignments.{index}.member {name} is assigned twice",
                    {"index": index, "name": repr(item.member)},
                )
            seen.add(item.member)
        return self


@dataclass(frozen=True)
class Assignment:
    member: str
    canonical: str
    confidence: float
    rationale: str


@dataclass(frozen=True)
class Verdict:
    """The domain result.

    Distinct from :class:`JudgeResponse`, which is only the wire shape.
    ``abstained`` and ``repair_used`` are things the runtime knows and the model
    never sends.
    """

    assignments: tuple[Assignment, ...]
    abstained: tuple[str, ...] = ()
    repair_used: bool = False

    def by_member(self) -> dict[str, Assignment]:
        return {item.member: item for item in self.assignments}


class JudgeProvider(Protocol):
    """Text in, text out. Any chat model fits behind this."""

    def complete(self, system: str, user: str) -> str: ...


SYSTEM_PROMPT = """You resolve entity aliases. You are given a list of candidate names that a \
clustering step believes may refer to the same real-world entity. The clustering step is \
unreliable and frequently groups unrelated entities that merely share a descriptor word.

{depth}

Return ONLY a JSON object of this exact shape:

{{"assignments": [{{"member": "<input name, verbatim>", "canonical": "<input name, verbatim>", \
"confidence": <number 0.0-1.0>, "rationale": "<one short sentence>"}}]}}

Rules:
- Every "member" must appear verbatim in the input list.
- Every "canonical" must ALSO appear verbatim in the input list. Choose the best existing name; \
never invent, reformat, or correct a name.
- One cluster may legitimately contain several distinct entities. Assign them different \
canonicals. Do not force a single answer.
- Omit any member you are not confident about. An omitted member is reviewed by a human, which \
is the correct outcome when the evidence is weak.
- Confidence must reflect genuine certainty. Reserve values above 0.9 for cases where the names \
are unambiguously the same entity."""


def build_user_prompt(members: Sequence[str]) -> str:
    listing = json.dumps(list(members), indent=2)
    return f"Candidate names:\n{listing}\n\nReturn the JSON object now."


def _strip_fence(payload: str) -> str:
    """Unwrap ```json fences.

    Common enough to handle here rather than spending a repair round-trip on it.
    """
    text = payload.strip()
    if not text.startswith("```"):
        return text
    text = text.split("```")[1] if "```" in text[3:] else text[3:]
    if text.startswith("json"):
        text = text[4:]
    return text.strip()


def parse_verdict(payload: str, members: Sequence[str]) -> Verdict:
    """Parse and validate a judge response.

    Raises:
        SchemaError: with a message specific enough to feed back verbatim as a
            repair instruction.
    """
    try:
        data = json.loads(_strip_fence(payload))
    except json.JSONDecodeError as error:
        raise SchemaError(f"response is not valid JSON: {error}") from error

    try:
        response = JudgeResponse.model_validate(data, context={"allowed": set(members)})
    except ValidationError as error:
        raise SchemaError.from_validation_error(error) from error

    assignments = tuple(
        Assignment(item.member, item.canonical, item.confidence, item.rationale.strip())
        for item in response.assignments
    )
    abstained = tuple(sorted(set(members) - {item.member for item in assignments}))
    return Verdict(assignments=assignments, abstained=abstained)


@dataclass
class Judge:
    """Runs one cluster through the provider and the validation ladder."""

    provider: JudgeProvider
    definition: ResolutionDefinition
    calls: int = 0
    repairs: int = 0
    abstentions: int = 0
    transcript: list[dict[str, Any]] = field(default_factory=list)

    def adjudicate(self, members: Sequence[str]) -> Verdict:
        system = SYSTEM_PROMPT.format(depth=self.definition.depth.instruction)
        user = build_user_prompt(members)

        self.calls += 1
        raw = self.provider.complete(system, user)
        try:
            return parse_verdict(raw, members)
        except SchemaError as first_error:
            self.repairs += 1
            repair_prompt = (
                f"{user}\n\nYour previous response failed validation.\n\n"
                f"Errors:\n{first_error}\n\nPrevious response:\n{raw}\n\n"
                "Return a corrected JSON object that satisfies every rule. "
                "Output only the JSON."
            )
            self.calls += 1
            repaired = self.provider.complete(system, repair_prompt)
            try:
                verdict = parse_verdict(repaired, members)
            except SchemaError as second_error:
                # Two structured failures on the same cluster indicate the model
                # cannot satisfy the contract for this input. Guessing here is
                # exactly the behaviour that puts bad records into memory.
                self.abstentions += 1
                self.transcript.append(
                    {
                        "members": list(members),
                        "outcome": "ABSTAINED",
                        "first_error": str(first_error),
                        "second_error": str(second_error),
                    }
                )
                return Verdict(assignments=(), abstained=tuple(members), repair_used=True)
            self.transcript.append(
                {"members": list(members), "outcome": "REPAIRED", "error": str(first_error)}
            )
            return Verdict(verdict.assignments, verdict.abstained, repair_used=True)


class OpenAIJudge:
    """Adapter for a hosted chat model.

    Prefers the provider's native structured-output mode, passing
    :class:`JudgeResponse` as the response format so the shape is enforced
    server-side. It still returns the raw JSON string, because
    :func:`parse_verdict` has to run either way -- the provider can guarantee
    the schema, but only the validator knows which names were sent, and
    therefore whether ``canonical`` was selected or invented.

    Falls back to plain JSON mode on SDKs without ``.parse``. The ``openai``
    package is imported lazily. Point ``client`` at an ``AzureOpenAI`` instance
    to run against a deployment.
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        *,
        client: object | None = None,
        temperature: float = 0.0,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self._client = client

    def complete(self, system: str, user: str) -> str:
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI()
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        parse = getattr(getattr(self._client.chat.completions, "parse", None), "__call__", None)
        if parse is not None:
            response = parse(
                model=self.model,
                temperature=self.temperature,
                response_format=JudgeResponse,
                messages=messages,
            )
        else:
            response = self._client.chat.completions.create(  # type: ignore[attr-defined]
                model=self.model,
                temperature=self.temperature,
                response_format={"type": "json_object"},
                messages=messages,
            )
        return response.choices[0].message.content or ""
