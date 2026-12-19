"""Parse a company name into its parts.

A supplier name has four kinds of words:

- the core name, which identifies the company ("acme");
- a legal form ("Ltd", "GmbH & Co. KG", "Pvt. Ltd.");
- a country word ("UK", "(India)", "Deutschland");
- descriptor words that many companies share ("holdings", "services").

Matching works on the core name. The other parts are evidence: two names with
different legal forms in different countries are less likely to be one company.

The parser is deterministic and has no model. Legal forms come from
``data/legal_forms.csv``, one row per form, so a new country is a data change.
"""

from __future__ import annotations

import csv
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources

from .definitions.supplier import SECTOR_DESCRIPTORS

_PUNCTUATION = re.compile(r"[^0-9a-z\s]+")
_WHITESPACE = re.compile(r"\s+")
_PARENS = re.compile(r"\(([^)]*)\)")

# Country words, mapped to ISO 3166-1 alpha-2 codes.
COUNTRY_WORDS: dict[str, str] = {
    "uk": "GB", "gb": "GB", "united kingdom": "GB", "great britain": "GB",
    "england": "GB", "scotland": "GB", "wales": "GB",
    "us": "US", "usa": "US", "united states": "US", "america": "US",
    "fr": "FR", "france": "FR",
    "de": "DE", "germany": "DE", "deutschland": "DE",
    "no": "NO", "norway": "NO", "norge": "NO",
    "in": "IN", "india": "IN",
    "ie": "IE", "ireland": "IE",
    "nl": "NL", "netherlands": "NL", "nederland": "NL",
    "be": "BE", "belgium": "BE", "belgique": "BE",
    "ch": "CH", "switzerland": "CH", "schweiz": "CH", "suisse": "CH",
    "at": "AT", "austria": "AT", "osterreich": "AT",
    "es": "ES", "spain": "ES", "espana": "ES",
    "it": "IT", "italy": "IT", "italia": "IT",
    "se": "SE", "sweden": "SE", "sverige": "SE",
    "dk": "DK", "denmark": "DK", "danmark": "DK",
    "fi": "FI", "finland": "FI", "suomi": "FI",
    "ca": "CA", "canada": "CA",
    "au": "AU", "australia": "AU",
    "nz": "NZ", "new zealand": "NZ",
    "sg": "SG", "singapore": "SG",
    "hk": "HK", "hong kong": "HK",
    "jp": "JP", "japan": "JP",
    "cn": "CN", "china": "CN",
    "kr": "KR", "korea": "KR",
    "br": "BR", "brazil": "BR", "brasil": "BR",
    "mx": "MX", "mexico": "MX",
    "za": "ZA", "south africa": "ZA",
    "cz": "CZ", "czechia": "CZ", "czech republic": "CZ",
    "sk": "SK", "slovakia": "SK",
    "pl": "PL", "poland": "PL", "polska": "PL",
    "hu": "HU", "hungary": "HU",
    "gr": "GR", "greece": "GR",
    "pt": "PT", "portugal": "PT",
    "ro": "RO", "romania": "RO",
}

# Two-letter codes are also words ("in", "no", "at", "be", "it"). Outside
# parentheses, only these unambiguous forms count as a country word.
_BARE_COUNTRY_WORDS = {w for w in COUNTRY_WORDS if len(w) > 2} | {"uk", "usa"}


@dataclass(frozen=True)
class LegalForm:
    form: str
    countries: tuple[str, ...]
    name: str


@dataclass(frozen=True)
class ParsedName:
    """One company name, split into parts.

    ``core`` is never empty for a non-empty name. If every word is a
    descriptor ("Global Solutions Ltd"), the descriptors are kept as the core,
    because the name must still differ from every other such name.
    """

    raw: str
    core: str
    legal_form: LegalForm | None
    country: str | None
    countries: tuple[str, ...]
    descriptors: tuple[str, ...]
    words: tuple[str, ...] = ()
    """Every word left after the legal form and country are removed, in order."""

    @property
    def acronym(self) -> str:
        """Initials of ``words``: "International Business Machines" -> "ibm"."""
        return "".join(w[0] for w in self.words) if len(self.words) >= 2 else ""

    def as_dict(self) -> dict:
        return {
            "raw": self.raw,
            "core": self.core,
            "legal_form": self.legal_form.form if self.legal_form else None,
            "legal_form_name": self.legal_form.name if self.legal_form else None,
            "country": self.country,
            "countries": list(self.countries),
            "descriptors": list(self.descriptors),
        }


@lru_cache(maxsize=1)
def legal_forms() -> dict[tuple[str, ...], LegalForm]:
    """Load the legal-form table, keyed by its token sequence."""
    table: dict[tuple[str, ...], LegalForm] = {}
    path = resources.files("supplier_name_match") / "data" / "legal_forms.csv"
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            tokens = tuple(row["form"].split())
            table[tokens] = LegalForm(
                form=row["form"],
                countries=tuple(row["countries"].split()),
                name=row["name"],
            )
    return table


def _fold(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii").casefold()
    text = _PUNCTUATION.sub(" ", text)
    return _rejoin_initials(_WHITESPACE.sub(" ", text).strip().split())


def _rejoin_initials(tokens: list[str]) -> list[str]:
    """Join runs of single letters: "s a r l" -> "sarl", "a b b" -> "abb"."""
    out: list[str] = []
    run: list[str] = []
    for token in [*tokens, ""]:
        if len(token) == 1 and token.isalpha():
            run.append(token)
            continue
        if run:
            out.append("".join(run))
            run = []
        if token:
            out.append(token)
    return out


def _country_at_end(tokens: list[str], *, bare: bool) -> tuple[str | None, int]:
    """Return (ISO code, number of tokens) for a country word at the end."""
    allowed = _BARE_COUNTRY_WORDS if bare else COUNTRY_WORDS.keys()
    for n in (2, 1):
        if len(tokens) > n or (not bare and len(tokens) == n):
            phrase = " ".join(tokens[-n:])
            if phrase in allowed:
                return COUNTRY_WORDS[phrase], n
    return None, 0


def _legal_form_at_end(tokens: list[str]) -> tuple[LegalForm | None, int]:
    table = legal_forms()
    longest = max(len(key) for key in table)
    # Keep at least one token, so "Limited" alone is a name, not a form.
    for n in range(min(longest, len(tokens) - 1), 0, -1):
        form = table.get(tuple(tokens[-n:]))
        if form is not None:
            return form, n
    return None, 0


def parse_company_name(raw: str) -> ParsedName:
    """Split a company name into core name, legal form, country and descriptors.

    >>> p = parse_company_name("ACME Holdings (UK) Ltd.")
    >>> p.core, p.legal_form.form, p.country, p.descriptors
    ('acme', 'ltd', 'GB', ('holdings',))
    """
    text = str(raw)
    country: str | None = None

    # A country word in parentheses is a strong hint: "Acme (UK) Ltd".
    # Other text in parentheses stays where it is: "Acme (Bristol) Ltd".
    def _paren(match: re.Match) -> str:
        nonlocal country
        inner = _fold(match.group(1))
        code, n = _country_at_end(inner, bare=False)
        if code and n == len(inner):
            country = country or code
            return " "
        return " " + match.group(1) + " "

    text = _PARENS.sub(_paren, text)

    tokens = _fold(text)
    legal_form: LegalForm | None = None

    # Strip from the end: legal forms and country words, in any order, up to
    # three times ("Acme Ltd UK", "Acme UK Ltd", "Acme GmbH & Co. KG").
    for _ in range(3):
        form, n = _legal_form_at_end(tokens)
        if form is not None and legal_form is None:
            legal_form, tokens = form, tokens[:-n]
            continue
        code, n = _country_at_end(tokens, bare=True)
        if code is not None:
            country = country or code
            tokens = tokens[:-n]
            continue
        break

    descriptors = tuple(t for t in tokens if t in SECTOR_DESCRIPTORS)
    core_tokens = [t for t in tokens if t not in SECTOR_DESCRIPTORS]
    if not core_tokens:
        core_tokens, descriptors = tokens, ()

    if legal_form is not None and legal_form.countries:
        candidates = legal_form.countries
    else:
        candidates = ()
    if country is None and len(candidates) == 1:
        country = candidates[0]
    countries = (country,) if country else candidates

    return ParsedName(
        raw=raw,
        core=" ".join(core_tokens),
        legal_form=legal_form,
        country=country,
        countries=countries,
        descriptors=descriptors,
        words=tuple(tokens),
    )
