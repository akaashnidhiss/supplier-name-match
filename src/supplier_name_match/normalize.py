"""Deterministic normalization, run before anything expensive.

Every downstream stage is cheaper and more accurate when it operates on
normalized text: fewer unique strings to embed, fewer spurious neighbours in
vector space, fewer tokens per judge prompt.

Normalization is intentionally boring and fully deterministic. It has no
provider, no randomness, and no model. That matters because it is the only
stage whose output is reused as a dictionary key -- an unstable normalizer
would silently partition the golden store.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from .definition import ResolutionDefinition

_PUNCTUATION = re.compile(r"[^0-9A-Za-z\s]+")
_WHITESPACE = re.compile(r"\s+")
_LONG_DIGITS = re.compile(r"\d{4,}")


@dataclass(frozen=True)
class Normalized:
    """Result of normalizing one raw string.

    ``dropped`` is kept for explainability: when a reviewer disagrees with a
    merge, the first question is always which tokens were discarded.
    """

    raw: str
    text: str
    tokens: tuple[str, ...]
    dropped: tuple[str, ...]

    @property
    def is_degenerate(self) -> bool:
        """True when normalization stripped the name down to nothing useful.

        Degenerate names must not be clustered. A supplier called "Global
        Solutions Ltd" normalizes to the empty string, and every other
        fully-stripped name would then look identical to it.
        """
        return len(self.text) < 2


def normalize(raw: str, definition: ResolutionDefinition) -> Normalized:
    """Normalize one raw entity name under a definition.

    The pipeline is: unicode fold, case fold, strip punctuation, drop long
    digit runs (account and PO numbers), then remove noise tokens.

    Noise removal never empties the name. If every token is noise the original
    token sequence is kept, because a name made entirely of descriptors still
    has to be distinguishable from every other such name.
    """
    folded = unicodedata.normalize("NFKD", str(raw))
    folded = folded.encode("ascii", "ignore").decode("ascii")
    folded = folded.casefold()
    folded = _LONG_DIGITS.sub(" ", folded)
    folded = _PUNCTUATION.sub(" ", folded)
    folded = _WHITESPACE.sub(" ", folded).strip()

    tokens = _rejoin_initials(folded.split())
    if not tokens:
        return Normalized(raw=raw, text="", tokens=(), dropped=())

    kept = tuple(token for token in tokens if not definition.is_noise(token))
    dropped = tuple(token for token in tokens if definition.is_noise(token))

    # Refusing to return an empty name is the single most important rule here.
    # Without it, every all-noise name collapses to "" and merges with the rest.
    if not kept:
        kept, dropped = tokens, ()

    return Normalized(raw=raw, text=" ".join(kept), tokens=kept, dropped=dropped)


def _rejoin_initials(tokens: list[str]) -> tuple[str, ...]:
    """Glue runs of single characters back into one token.

    Stripping punctuation turns "A.B.B." into "a b b" and "S.A." into "s a",
    which then match neither the original name nor the noise list. Rejoining
    consecutive single characters recovers "abb" and "sa", so punctuated
    initialisms and dotted legal forms normalize the same as their undotted
    spellings. Both are extremely common in supplier masters.
    """
    out: list[str] = []
    run: list[str] = []
    for token in tokens:
        if len(token) == 1 and token.isalpha():
            run.append(token)
            continue
        if len(run) > 1:
            out.append("".join(run))
        elif run:
            out.append(run[0])
        run = []
        out.append(token)
    if len(run) > 1:
        out.append("".join(run))
    elif run:
        out.append(run[0])
    return tuple(out)


def normalize_all(
    raws: list[str], definition: ResolutionDefinition
) -> dict[str, Normalized]:
    """Normalize a batch, deduplicating identical raw strings."""
    out: dict[str, Normalized] = {}
    for raw in raws:
        if raw not in out:
            out[raw] = normalize(raw, definition)
    return out
