from supplier_name_match import GoldenStore, HashingEmbedder, cluster
from supplier_name_match.corrections import Answer
from supplier_name_match.definitions.supplier import supplier_definition


def vectors(names):
    embedder = HashingEmbedder()
    return dict(zip(names, embedder.embed(names)))


def test_embeddings_are_stable_across_calls_and_processes():
    """Recall depends on this. Python salts builtin string hashing per process."""
    assert HashingEmbedder().embed(["acme corp"]) == HashingEmbedder().embed(["acme corp"])


def test_identical_names_are_maximally_similar():
    from supplier_name_match import cosine

    left, right = HashingEmbedder().embed(["acme corp", "acme corp"])
    assert cosine(left, right) == 1.0


def test_clusters_are_ordered_deterministically():
    names = ["acme corp", "acme corporation", "acme", "zeta", "beta industries"]
    first = cluster(vectors(names), threshold=0.5, max_members=25)
    second = cluster(vectors(list(reversed(names))), threshold=0.5, max_members=25)
    assert [item.members for item in first] == [item.members for item in second]


def test_oversized_groups_are_split_not_truncated():
    """Dropping the tail of a big cluster silently loses entities."""
    names = [f"acme division {i:02d}" for i in range(30)]
    clusters = cluster(vectors(names), threshold=0.3, max_members=10)
    covered = {member for item in clusters for member in item.members}
    assert covered == set(names)


def test_a_lone_name_is_a_singleton():
    clusters = cluster(vectors(["solitary vendor"]), threshold=0.9, max_members=25)
    assert clusters[0].is_singleton


def test_store_round_trips_through_disk(tmp_path):
    definition = supplier_definition()
    store = GoldenStore()
    vector = HashingEmbedder().embed(["acme"])[0]
    store.promote("Acme Corp", ["Acme Corp Ltd"], "acme", vector, definition, confidence=0.9)

    path = tmp_path / "store.json"
    store.save(path)
    reloaded = GoldenStore.load(path)

    record = reloaded.records_in(definition.scope)[0]
    assert record.canonical == "Acme Corp"
    assert record.recorded_names == {"Acme Corp Ltd"}
    assert record.knows("acme corp ltd")  # case-insensitive


def test_store_is_written_as_entity_name_to_recorded_names(tmp_path):
    """The file should be readable without knowing the code."""
    import json

    definition = supplier_definition()
    store = GoldenStore()
    for raw in ("Acme Corp Ltd", "ACME INDUSTRIAL SUPPLY CO"):
        store.promote("Acme Corp", [raw], "acme", HashingEmbedder().embed(["acme"])[0],
                      definition, confidence=0.9)

    path = tmp_path / "store.json"
    store.save(path)
    entity = json.loads(path.read_text())["entities"][0]

    assert entity["entity_name"] == "Acme Corp"
    # Raw spellings as they arrived, not the reduced forms.
    assert entity["recorded_names"] == ["ACME INDUSTRIAL SUPPLY CO", "Acme Corp Ltd"]


def test_loading_an_unknown_schema_version_fails_loudly(tmp_path):
    path = tmp_path / "store.json"
    path.write_text('{"schema_version": 99, "entities": []}')
    try:
        GoldenStore.load(path)
    except ValueError as error:
        assert "schema_version" in str(error)
    else:
        raise AssertionError("expected a refusal to load an unknown schema")


def test_a_missing_store_is_an_empty_store_not_an_error(tmp_path):
    assert len(GoldenStore.load(tmp_path / "absent.json")) == 0


def test_review_reassigns_a_name_away_from_the_wrong_entity():
    definition = supplier_definition()
    store = GoldenStore()
    vector = HashingEmbedder().embed(["chevron"])[0]
    store.promote("Chevron Products", ["CHEVRON U.S.A. INC."], "chevron", vector,
                  definition, confidence=0.8)

    store.apply_review("CHEVRON U.S.A. INC.", "Chevron Corporation", "chevron", vector, definition)

    old = [r for r in store.records_in(definition.scope) if r.canonical == "Chevron Products"][0]
    new = [r for r in store.records_in(definition.scope) if r.canonical == "Chevron Corporation"][0]
    assert not old.knows("CHEVRON U.S.A. INC.")
    assert new.knows("chevron u.s.a. inc.")
    assert new.verified_by_human
