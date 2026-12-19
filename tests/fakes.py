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

from supplier_name_match.definition import ResolutionDefinition
from supplier_name_match.normalize import normalize


def jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def shouted(name: str) -> bool:
    letters = [character for character in name if character.isalpha()]
    return bool(letters) and all(character.isupper() for character in letters)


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
        # The judge is given raw names. A real model reads past legal forms and
        # descriptors on its own; this double has to be told to, so it compares
        # normalized token sets while still answering with the raw name.
        tokens = {name: set(normalize(name, self.definition).tokens) for name in members}

        assignments = []
        for group in self._subgroup(members, tokens):
            canonical = self._canonical(group, tokens)
            for member in sorted(group):
                assignments.append(
                    {
                        "member": member,
                        "canonical": canonical,
                        "confidence": 0.95
                        if member == canonical
                        else round(0.55 + 0.4 * jaccard(tokens[member], tokens[canonical]), 3),
                        "rationale": "token overlap only; no world knowledge",
                    }
                )
        return json.dumps({"assignments": assignments})

    def _canonical(self, group: list[str], tokens: dict[str, set[str]]) -> str:
        """Pick the label: not SHOUTED, then least cluttered, then stable."""
        parent = self.definition.depth.value == "PARENT"
        return min(
            sorted(group),
            key=lambda name: (
                shouted(name),
                len(tokens[name]) if parent else -len(tokens[name]),
                len(name),
                name,
            ),
        )

    def _subgroup(self, members: list[str], tokens: dict[str, set[str]]) -> list[list[str]]:
        ordered = sorted(members)
        parent = {name: name for name in ordered}

        def find(name: str) -> str:
            while parent[name] != name:
                parent[name] = parent[parent[name]]
                name = parent[name]
            return name

        for i, left in enumerate(ordered):
            for right in ordered[i + 1 :]:
                if jaccard(tokens[left], tokens[right]) >= self.MIN_TOKEN_OVERLAP:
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
