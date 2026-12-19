import pytest

from supplier_name_match import Depth, ResolutionDefinition


def test_recall_bar_must_be_at_least_the_cluster_bar():
    """Answering from memory has to be stricter than proposing a merge."""
    with pytest.raises(ValueError, match="recall_threshold"):
        ResolutionDefinition(name="t", cluster_threshold=0.9, recall_threshold=0.5)


def test_thresholds_are_bounded():
    with pytest.raises(ValueError, match="cluster_threshold"):
        ResolutionDefinition(name="t", cluster_threshold=1.4)


def test_fingerprint_changes_when_meaning_changes():
    base = ResolutionDefinition(name="t", noise_tokens=frozenset({"inc"}))
    assert base.fingerprint != ResolutionDefinition(
        name="t", noise_tokens=frozenset({"inc", "llc"})
    ).fingerprint
    assert base.fingerprint != ResolutionDefinition(name="t", depth=Depth.OPERATING_UNIT).fingerprint


def test_fingerprint_is_stable_for_equal_definitions():
    left = ResolutionDefinition(name="t", noise_tokens=frozenset({"inc", "llc"}))
    right = ResolutionDefinition(name="t", noise_tokens=frozenset({"llc", "inc"}))
    assert left.fingerprint == right.fingerprint


def test_scope_is_versioned():
    assert ResolutionDefinition(name="supplier", version=3).scope == "supplier@v3"
