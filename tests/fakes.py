"""Test doubles.

``FakeJudge`` is a deterministic stand-in for a chat model, so the test suite
and the offline demo exercise the real pipeline -- normalization, recall,
clustering, schema validation, promotion -- without a network call.

It is not a fallback and not the algorithm. It matches on token overlap and has
no knowledge of the world, so it cannot tell that "IBM" and "International
Business Machines" are one company. Anything it decides, a real model decides
better.
"""

from __future__ import annotations

import json

from entity_resolution.definition import ResolutionDefinition


def jaccard(left: str, right: str) -> float:
    left_tokens, right_tokens = set(left.split()), set(right.split())
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


class FakeJudge:
    """Deterministic judge. Groups by token overlap, never by meaning."""

    #: Clustering runs on embedding distance, which rates "schneider" and
    #: "schneider electric" as near-identical. Requiring token overlap as well
    #: stops a heavily-stripped name from swallowing a longer, more specific
    #: one -- the most common false merge in entity data.
    MIN_TOKEN_OVERLAP = 0.6

    def __init__(self, definition: ResolutionDefinition) -> None:
        self.definition = definition

    def complete(self, system: str, user: str) -> str:
        members: list[str] = json.loads(
            user.split("Candidate names:\n", 1)[1].rsplit("\n\nReturn", 1)[0]
        )
        assignments = []
        for group in self._subgroup(members):
            canonical = (
                min(sorted(group), key=len)
                if self.definition.depth.value == "PARENT"
                else max(sorted(group), key=len)
            )
            for member in sorted(group):
                assignments.append(
                    {
                        "member": member,
                        "canonical": canonical,
                        "confidence": 0.95
                        if member == canonical
                        else round(0.55 + 0.4 * jaccard(member, canonical), 3),
                        "rationale": "token overlap only; no world knowledge",
                    }
                )
        return json.dumps({"assignments": assignments})

    def _subgroup(self, members: list[str]) -> list[list[str]]:
        ordered = sorted(members)
        parent = {name: name for name in ordered}

        def find(name: str) -> str:
            while parent[name] != name:
                parent[name] = parent[parent[name]]
                name = parent[name]
            return name

        for i, left in enumerate(ordered):
            for right in ordered[i + 1 :]:
                if jaccard(left, right) >= self.MIN_TOKEN_OVERLAP:
                    a, b = find(left), find(right)
                    if a != b:
                        parent[max(a, b)] = min(a, b)

        groups: dict[str, list[str]] = {}
        for name in ordered:
            groups.setdefault(find(name), []).append(name)
        return [groups[key] for key in sorted(groups)]


class ScriptedJudge:
    """Replays canned responses in order. Used to test the repair ladder."""

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.prompts: list[str] = []

    def complete(self, system: str, user: str) -> str:
        self.prompts.append(user)
        return self.responses.pop(0) if self.responses else "{}"
