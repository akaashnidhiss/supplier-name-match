from supplier_name_match import Depth, ResolutionDefinition, normalize
from supplier_name_match.definitions.supplier import supplier_definition


def make(**kwargs) -> ResolutionDefinition:
    base = {"name": "t", "noise_tokens": frozenset({"inc", "energy", "global"})}
    return ResolutionDefinition(**{**base, **kwargs})


def test_strips_legal_forms_punctuation_and_case():
    definition = supplier_definition()
    assert normalize("SCHNEIDER ELECTRIC INDUSTRIES SAS", definition).text == "schneider electric"
    assert normalize("Acme Industrial Supply Co", definition).text == "acme"


def test_unicode_folds_to_ascii():
    definition = supplier_definition()
    assert normalize("Nestlé S.A.", definition).text == normalize("Nestle SA", definition).text


def test_long_digit_runs_are_dropped_but_short_ones_kept():
    definition = supplier_definition()
    assert normalize("Vendor 1029384756", definition).text == "vendor"
    # Short numbers are frequently part of the identity ("3M", "Web 2.0 Ltd").
    assert "3" in normalize("3M Company", definition).text


def test_all_noise_name_keeps_its_tokens():
    """The rule that stops every stripped-to-empty name merging together."""
    definition = make()
    result = normalize("Global Energy Inc", definition)
    assert result.text == "global energy inc"
    assert result.dropped == ()


def test_protected_tokens_survive_the_noise_list():
    definition = make(protected_tokens=frozenset({"energy"}))
    assert normalize("Schneider Energy Inc", definition).text == "schneider energy"


def test_dropped_tokens_are_reported_for_explainability():
    definition = make()
    assert set(normalize("Acme Energy Inc", definition).dropped) == {"energy", "inc"}


def test_degenerate_names_are_flagged():
    assert normalize("!!!", make()).is_degenerate
    assert not normalize("Acme Corp", supplier_definition()).is_degenerate


def test_depth_does_not_affect_normalization():
    parent = normalize("Siemens Energy GmbH", make(depth=Depth.PARENT))
    unit = normalize("Siemens Energy GmbH", make(depth=Depth.OPERATING_UNIT))
    assert parent.text == unit.text


def test_dotted_legal_forms_match_their_undotted_spelling():
    """"S.A." must normalize like "SA", or punctuated names never match."""
    definition = supplier_definition()
    assert normalize("Nestle S.A.", definition).text == normalize("Nestle SA", definition).text


def test_punctuated_initialisms_rejoin():
    definition = supplier_definition()
    assert normalize("A.B.B. Group Holdings", definition).text == "abb"
    assert normalize("ABB Ltd", definition).text == "abb"


def test_a_single_trailing_initial_is_not_glued_to_nothing():
    definition = supplier_definition()
    assert normalize("Acme J Partners", definition).text == "acme j"
