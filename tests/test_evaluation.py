from supplier_name_match import Decision, Mention, Resolution, score


def resolution(mention_id, raw, canonical, decision=Decision.JUDGE):
    return Resolution(
        mention_id=mention_id, raw=raw, normalized=raw.lower(),
        canonical=canonical, confidence=0.9, decision=decision,
    )


def test_one_large_error_sinks_weighted_accuracy_while_plain_accuracy_holds():
    """The metric this module exists for.

    999 correct $50 rows and one wrong $15M row is 99.9% accurate and a bad
    run: the category baseline the client sees is wrong by $15M.
    """
    mentions = [Mention(f"M{i}", f"small {i}", weight=50.0) for i in range(999)]
    mentions.append(Mention("BIG", "enterprise it contract", weight=15_000_000.0))

    resolutions = [resolution(f"M{i}", f"small {i}", "Small Co") for i in range(999)]
    resolutions.append(resolution("BIG", "enterprise it contract", "Office Supplies"))

    truth = {f"small {i}": "Small Co" for i in range(999)}
    truth["enterprise it contract"] = "Enterprise IT Vendor"

    card = score(mentions, resolutions, truth)

    assert card.accuracy > 0.998
    assert card.weighted_accuracy < 0.01
    assert card.weighted_gap > 0.98
    assert card.largest_error.weight == 15_000_000.0


def test_gate_fails_on_weighted_accuracy_not_plain_accuracy():
    mentions = [Mention("A", "a", weight=1.0), Mention("B", "b", weight=1000.0)]
    resolutions = [resolution("A", "a", "A Co"), resolution("B", "b", "Wrong Co")]
    truth = {"a": "A Co", "b": "B Co"}

    passed, message = score(mentions, resolutions, truth).gate(min_weighted_accuracy=0.95)

    assert not passed
    assert "FAIL" in message and "largest miss" in message


def test_gate_passes_when_the_expensive_rows_are_right():
    mentions = [Mention("A", "a", weight=1.0), Mention("B", "b", weight=1000.0)]
    resolutions = [resolution("A", "a", "Wrong Co"), resolution("B", "b", "B Co")]
    truth = {"a": "A Co", "b": "B Co"}

    passed, _ = score(mentions, resolutions, truth).gate(min_weighted_accuracy=0.95)
    assert passed


def test_abstentions_are_excluded_from_correctness_by_default():
    """A declined row costs review time, not correctness."""
    mentions = [Mention("A", "a", weight=1.0)]
    resolutions = [resolution("A", "a", "a", decision=Decision.ABSTAINED)]

    card = score(mentions, resolutions, {"a": "A Co"})
    assert card.abstained == 1
    assert card.total == 0

    strict = score(mentions, resolutions, {"a": "A Co"}, abstention_counts_as_error=True)
    assert strict.total == 1
    assert strict.accuracy == 0.0
