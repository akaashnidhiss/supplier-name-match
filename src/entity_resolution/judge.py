"""Adjudication: turning a proposed cluster into canonical assignments.

The judge is the only stage that costs inference, so it is the only stage the
rest of the design works to avoid. It runs on what recall could not answer and
clustering could not trivially settle.

Two invariants make its output safe to write into durable memory:

**Constrained output.** A canonical name must be one of the cluster members.
The judge selects; it does not invent. That turns hallucination from a
semantic problem into a validation error the runtime can catch mechanically.

**Abstention is allowed.** The judge may decline a member. Declining costs one
review-queue row; a confident wrong merge costs an incorrect record that every
later run inherits, so the asymmetry is priced into the prompt and the schema.

Validation is a three-pass ladder, and each pass is strictly cheaper than the
error it prevents:

1. Validate the raw response against the schema.
2. On failure, send the *exact* validation error plus the malformed payload
   back for one repair attempt. Most real failures are shape errors -- a
   trailing comment, a renamed field, a canonical that is not in the input --
   and stating the specific violation fixes them far more reliably than
   re-issuing the original prompt.
3. On a second failure, abstain for the whole cluster and route it to review.
   The workflow never falls back to a guess.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

from .definition import ResolutionDefinition


class SchemaError(ValueError):
    """Raised when a judge response does not satisfy the output contract."""


@dataclass(frozen=True)
class Assignment:
    member: str
    canonical: str
    confidence: float
    rationale: str


@dataclass(frozen=True)
class Verdict:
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


def parse_verdict(payload: str, members: Sequence[str]) -> Verdict:
    """Parse and validate a judge response.

    Raises:
        SchemaError: with a message specific enough to be fed back verbatim as
            a repair instruction.
    """
    text = payload.strip()
    if text.startswith("```"):
        # Fenced output is common enough to be worth handling here rather than
        # burning a repair round-trip on it.
        text = text.split("```")[1] if "```" in text[3:] else text[3:]
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise SchemaError(f"response is not valid JSON: {error}") from error

    if not isinstance(data, dict) or "assignments" not in data:
        raise SchemaError("response must be a JSON object with an 'assignments' key")
    raw_items = data["assignments"]
    if not isinstance(raw_items, list):
        raise SchemaError("'assignments' must be a list")

    allowed = set(members)
    seen: set[str] = set()
    assignments: list[Assignment] = []

    for index, item in enumerate(raw_items):
        if not isinstance(item, dict):
            raise SchemaError(f"assignments[{index}] must be an object")
        for key in ("member", "canonical", "confidence"):
            if key not in item:
                raise SchemaError(f"assignments[{index}] is missing required key '{key}'")

        member, canonical = item["member"], item["canonical"]
        if member not in allowed:
            raise SchemaError(
                f"assignments[{index}].member {member!r} is not one of the input names"
            )
        if canonical not in allowed:
            raise SchemaError(
                f"assignments[{index}].canonical {canonical!r} is not one of the input "
                "names; canonical must be selected from the input, never invented"
            )
        if member in seen:
            raise SchemaError(f"assignments[{index}].member {member!r} is assigned twice")
        seen.add(member)

        try:
            confidence = float(item["confidence"])
        except (TypeError, ValueError) as error:
            raise SchemaError(
                f"assignments[{index}].confidence must be a number, got "
                f"{item['confidence']!r}"
            ) from error
        if not 0.0 <= confidence <= 1.0:
            raise SchemaError(
                f"assignments[{index}].confidence must be within [0.0, 1.0], got {confidence}"
            )

        assignments.append(
            Assignment(
                member=member,
                canonical=canonical,
                confidence=confidence,
                rationale=str(item.get("rationale", "")).strip(),
            )
        )

    abstained = tuple(sorted(allowed - seen))
    return Verdict(assignments=tuple(assignments), abstained=abstained)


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
                f"{user}\n\nYour previous response was rejected by the schema "
                f"validator.\n\nValidator error: {first_error}\n\nPrevious response:\n"
                f"{raw}\n\nReturn a corrected JSON object that satisfies every rule. "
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

    Imported lazily so the package keeps zero required dependencies. Point
    ``client`` at an ``AzureOpenAI`` instance to run against a deployment.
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
        response = self._client.chat.completions.create(  # type: ignore[attr-defined]
            model=self.model,
            temperature=self.temperature,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        return response.choices[0].message.content or ""
