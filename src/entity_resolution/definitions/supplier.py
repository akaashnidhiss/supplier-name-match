"""Supplier harmonization: the worked example.

This is domain data, not runtime code. It is here so the repository runs out
of the box; in a deployment the noise list is loaded from a table and extended
per client and per language without touching the workflow.

The noise list is the reason this pipeline works at all. Embeddings of raw
supplier names are dominated by the words every supplier shares -- legal forms
and sector descriptors -- so "Schneider Energy" and "Chevron Energy" land close
together on the strength of "Energy" alone. Stripping those tokens first is
what makes the remaining distance mean something.
"""

from __future__ import annotations

from ..definition import Depth, ResolutionDefinition

LEGAL_FORMS = {
    "ag", "as", "bv", "co", "company", "corp", "corporation", "gmbh", "inc",
    "incorporated", "kg", "kk", "llc", "llp", "ltd", "ltda", "nv", "oy", "plc",
    "pte", "pty", "pvt", "sa", "sarl", "sas", "se", "spa", "srl", "ug", "zoo",
}

SECTOR_DESCRIPTORS = {
    "energy", "engineering", "enterprise", "enterprises", "equipment",
    "group", "holding", "holdings", "industries", "industrial", "international",
    "logistics", "manufacturing", "materials", "partners", "products",
    "services", "solutions", "supply", "systems", "technologies", "technology",
}

GEOGRAPHY = {
    "america", "americas", "apac", "asia", "australia", "brasil", "brazil",
    "canada", "china", "deutschland", "emea", "espana", "europe", "france",
    "germany", "global", "india", "japan", "korea", "mexico", "nordic",
    "singapore", "uk", "usa", "worldwide",
}

# Words that are noise in most names but are the whole identity in a few.
# Without this list, "Energy Transfer" normalizes to "transfer" and merges with
# anything else that got stripped down to a generic word.
PROTECTED = {"energy", "global", "technology", "systems"}

NOISE_TOKENS = frozenset(LEGAL_FORMS | SECTOR_DESCRIPTORS | GEOGRAPHY)


def supplier_definition(
    *,
    depth: Depth = Depth.PARENT,
    version: int = 1,
    protect_ambiguous: bool = False,
) -> ResolutionDefinition:
    """Build the supplier definition.

    Args:
        depth: ``PARENT`` rolls divisions up into the parent company.
            ``OPERATING_UNIT`` keeps them apart. Neither is more correct --
            spend consolidation wants the first, benchmarking wants the second.
        protect_ambiguous: Keep tokens in :data:`PROTECTED` even where they are
            usually noise. Turn this on when the supplier list contains
            companies actually named after a sector.
    """
    return ResolutionDefinition(
        name="supplier-harmonization",
        version=version,
        noise_tokens=NOISE_TOKENS,
        protected_tokens=frozenset(PROTECTED) if protect_ambiguous else frozenset(),
        depth=depth,
        cluster_threshold=0.62,
        recall_threshold=0.93,
        promotion_threshold=0.75,
        max_cluster_members=25,
        metadata={"domain": "procurement", "example": "true"},
    )
