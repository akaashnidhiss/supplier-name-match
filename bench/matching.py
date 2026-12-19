"""Compare whole matchers: names in, groups of names out.

Every method gets the same test names and must return one group per company.
Methods that learn from labels get the same training names, from other
companies, so no test company is seen in training.

Scores:

- pairwise precision, recall and F1 over all pairs inside the groups;
- recall on hard pairs (core names differ after parsing);
- B-cubed F1, which weighs every name equally, not every pair;
- seconds, on one thread.

Run:

    python bench/matching.py --methods splink dedupe ours_strings
    python bench/matching.py --test 2000 --train 1000      # quick check

Writes bench/results/matching.csv and prints a Markdown table.
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
import random
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).parent))

import blocking  # noqa: E402
from supplier_name_match.parse import ParsedName, _fold, parse_company_name  # noqa: E402

HERE = Path(__file__).parent
RESULTS = HERE / "results" / "matching.csv"

Pair = tuple[int, int]


# ---------------------------------------------------------------- data


@dataclass
class Split:
    names: list[str]
    ids: list[str]
    parsed: list[ParsedName]

    @property
    def truth(self) -> set[Pair]:
        return blocking.true_pairs(self.ids)

    @property
    def hard(self) -> set[Pair]:
        return {(i, j) for i, j in self.truth if self.parsed[i].core != self.parsed[j].core}


def split(n_test: int, n_train: int, seed: int = 11) -> tuple[Split, Split]:
    names, ids = blocking.load()
    companies = sorted(set(ids))
    random.Random(seed).shuffle(companies)
    test_ids = set(companies[:n_test])
    train_ids = set(companies[n_test : n_test + n_train])

    def make(keep: set[str]) -> Split:
        rows = [(n, i) for n, i in zip(names, ids) if i in keep]
        return Split(
            names=[n for n, _ in rows],
            ids=[i for _, i in rows],
            parsed=[parse_company_name(n) for n, _ in rows],
        )

    return make(test_ids), make(train_ids)


# ---------------------------------------------------------------- scoring


def pairs_from_labels(labels: list[int]) -> set[Pair]:
    groups: dict[int, list[int]] = defaultdict(list)
    for i, label in enumerate(labels):
        groups[label].append(i)
    return {p for members in groups.values() for p in combinations(members, 2)}


def evaluate(labels: list[int], data: Split) -> dict:
    predicted = pairs_from_labels(labels)
    truth, hard = data.truth, data.hard
    tp = len(predicted & truth)
    precision = tp / len(predicted) if predicted else 1.0
    recall = tp / len(truth) if truth else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    # B-cubed
    pred_groups: dict[int, set[int]] = defaultdict(set)
    true_groups: dict[str, set[int]] = defaultdict(set)
    for i, (label, entity) in enumerate(zip(labels, data.ids)):
        pred_groups[label].add(i)
        true_groups[entity].add(i)
    bp = br = 0.0
    for i, (label, entity) in enumerate(zip(labels, data.ids)):
        overlap = len(pred_groups[label] & true_groups[entity])
        bp += overlap / len(pred_groups[label])
        br += overlap / len(true_groups[entity])
    bp, br = bp / len(labels), br / len(labels)
    b3 = 2 * bp * br / (bp + br)

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "recall_hard": round(len(predicted & hard) / len(hard), 4) if hard else 0.0,
        "bcubed_f1": round(b3, 4),
    }


# ---------------------------------------------------------------- clustering


def connected_components(n: int, edges: list[tuple[int, int, float]], threshold: float) -> list[int]:
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j, p in edges:
        if p >= threshold:
            parent[find(i)] = find(j)
    return [find(i) for i in range(n)]


def average_link(n: int, edges: list[tuple[int, int, float]], threshold: float) -> list[int]:
    """Merge groups best edge first, only if the mean score between them stays high.

    A pair with no edge counts as score 0. This stops the chain effect of
    connected components, where A~B and B~C merge A with C.
    """
    score = {(min(i, j), max(i, j)): p for i, j, p in edges}
    members: dict[int, list[int]] = {i: [i] for i in range(n)}
    label = list(range(n))
    for i, j, p in sorted(edges, key=lambda e: -e[2]):
        if p < threshold:
            break
        a, b = label[i], label[j]
        if a == b:
            continue
        cross = [score.get((min(x, y), max(x, y)), 0.0) for x in members[a] for y in members[b]]
        if sum(cross) / len(cross) < threshold:
            continue
        if len(members[a]) < len(members[b]):
            a, b = b, a
        for x in members[b]:
            label[x] = a
        members[a].extend(members.pop(b))
    return label


THRESHOLDS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]


def pick_threshold(cluster_at: Callable[[float], list[int]], data: Split) -> float:
    """Pick the threshold with the best pairwise F1 on training data."""
    best = max(THRESHOLDS, key=lambda t: evaluate(cluster_at(t), data)["f1"])
    print(f"    threshold {best}", file=sys.stderr)
    return best


# ---------------------------------------------------------------- features (ours)


class Features:
    """Pair features from the parser and string similarity."""

    def __init__(self, data: Split, vectors: dict[str, "object"] | None = None):
        from rapidfuzz.distance import JaroWinkler
        from rapidfuzz import fuzz

        self._jw = JaroWinkler.normalized_similarity
        self._tsr = fuzz.token_set_ratio
        self._ratio = fuzz.ratio
        self.data = data
        self.folded = [" ".join(_fold(n)) for n in data.names]
        df = Counter(t for p in data.parsed for t in set(p.core.split()))
        n = len(data.parsed)
        self.idf = {t: math.log((n + 1) / (c + 1)) + 1 for t, c in df.items()}
        self.vectors = vectors or {}

    def names(self) -> list[str]:
        return [
            "jw_core", "tsr_core", "ratio_raw", "idf_jaccard", "prefix", "acronym",
            "country_agree", "country_conflict", "form_conflict", "len_diff",
            *[f"cos_{k}" for k in self.vectors],
        ]

    def __call__(self, i: int, j: int) -> list[float]:
        a, b = self.data.parsed[i], self.data.parsed[j]
        ta, tb = set(a.core.split()), set(b.core.split())
        inter = sum(self.idf.get(t, 1) for t in ta & tb)
        union = sum(self.idf.get(t, 1) for t in ta | tb) or 1
        ca, cb = a.core.replace(" ", ""), b.core.replace(" ", "")
        row = [
            self._jw(a.core, b.core),
            self._tsr(a.core, b.core) / 100,
            self._ratio(self.folded[i], self.folded[j]) / 100,
            inter / union,
            float(ca.startswith(cb) or cb.startswith(ca)),
            float(bool(a.acronym) and a.acronym == cb or bool(b.acronym) and b.acronym == ca),
            float(a.country is not None and a.country == b.country),
            float(a.country is not None and b.country is not None and a.country != b.country),
            float(a.legal_form is not None and b.legal_form is not None and a.legal_form.form != b.legal_form.form),
            abs(len(ca) - len(cb)) / max(len(ca), len(cb), 1),
        ]
        for matrix in self.vectors.values():
            row.append(float(matrix[i] @ matrix[j]))
        return row


def candidates(data: Split, vectors: dict | None, k: int = 10) -> set[Pair]:
    prepared = blocking.Prepared(data.names)
    pairs = blocking.combined(prepared)
    for matrix in (vectors or {}).values():
        pairs |= knn_pairs(matrix, k)
    return pairs


def knn_pairs(matrix, k: int, chunk: int = 1024) -> set[Pair]:
    import numpy as np

    pairs: set[Pair] = set()
    for start in range(0, len(matrix), chunk):
        sims = matrix[start : start + chunk] @ matrix.T
        for row, i in enumerate(range(start, min(start + chunk, len(matrix)))):
            sims[row, i] = -1
        top = np.argpartition(-sims, k, axis=1)[:, :k]
        for row, js in enumerate(top):
            i = start + row
            pairs.update((min(i, int(j)), max(i, int(j))) for j in js)
    return pairs


def embed(names: list[str], model: str):
    import numpy as np
    from fastembed import TextEmbedding

    encoder = TextEmbedding(model_name=model, threads=1)
    matrix = np.array(list(encoder.embed(names, batch_size=256)), dtype="float32")
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-9
    return matrix


EMBEDDING_MODELS = {
    "bge_small_en": "BAAI/bge-small-en-v1.5",
    "multilingual_minilm": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
}


def ours(test: Split, train: Split, models: list[str], clustering: str = "average") -> list[int]:
    """Blocking (strings + optional embedding kNN), a learned pair score, clustering."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    def prepare(data: Split):
        vectors = {m: embed(data.names, EMBEDDING_MODELS[m]) for m in models}
        pairs = sorted(candidates(data, vectors))
        feats = Features(data, vectors)
        return pairs, [feats(i, j) for i, j in pairs]

    from sklearn.model_selection import cross_val_predict

    train_pairs, x_train = prepare(train)
    truth = train.truth
    y_train = [int(p in truth) for p in train_pairs]
    model = HistGradientBoostingClassifier(max_iter=200, random_state=0)
    cluster = average_link if clustering == "average" else connected_components

    # Out-of-fold scores on the training pairs, so the threshold is not tuned
    # on scores the model has memorised.
    oof = cross_val_predict(model, x_train, y_train, cv=5, method="predict_proba")[:, 1]
    train_edges = [(i, j, float(p)) for (i, j), p in zip(train_pairs, oof)]
    threshold = pick_threshold(lambda t: cluster(len(train.names), train_edges, t), train)

    model.fit(x_train, y_train)
    test_pairs, x_test = prepare(test)
    probs = model.predict_proba(x_test)[:, 1]
    edges = [(i, j, float(p)) for (i, j), p in zip(test_pairs, probs)]
    return cluster(len(test.names), edges, threshold)


# ---------------------------------------------------------------- rivals


def _frame(data: Split):
    import pandas as pd

    return pd.DataFrame({
        "id": range(len(data.names)),
        "core": [p.core for p in data.parsed],
        "first_word": [p.core.split()[0] if p.core else "" for p in data.parsed],
        "prefix4": [p.core.replace(" ", "")[:4] for p in data.parsed],
        "country": [p.country for p in data.parsed],
        "legal_form": [p.legal_form.form if p.legal_form else None for p in data.parsed],
    })


def _splink(data: Split, model: str | None = None):
    """Return (cluster_at, model_json). Trains by EM unless a saved model is given."""
    import json
    import tempfile

    import splink.comparison_library as cl
    from splink import Linker, SettingsCreator, block_on
    from splink.backends.duckdb import DuckDBAPI

    db = DuckDBAPI()
    df = db.register(_frame(data))
    if model is None:
        settings = SettingsCreator(
            link_type="dedupe_only",
            unique_id_column_name="id",
            comparisons=[
                cl.JaroWinklerAtThresholds("core", [0.95, 0.88, 0.75]).configure(
                    term_frequency_adjustments=True
                ),
                cl.ExactMatch("country"),
                cl.ExactMatch("legal_form"),
            ],
            blocking_rules_to_generate_predictions=[block_on("first_word"), block_on("prefix4")],
        )
        linker = Linker(df, settings, log_level=logging.WARNING)
        linker.training.estimate_probability_two_random_records_match([block_on("core")], recall=0.8)
        linker.training.estimate_u_using_random_sampling(max_pairs=1e6)
        linker.training.estimate_parameters_using_expectation_maximisation(block_on("first_word"))
        linker.training.estimate_parameters_using_expectation_maximisation(block_on("country"))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            linker.misc.save_model_to_json(str(path), overwrite=True)
            model = path.read_text()
    else:
        settings = json.loads(model)
        linker = Linker(df, settings, log_level=logging.WARNING)
    predictions = linker.inference.predict(threshold_match_probability=0.01)

    def cluster_at(threshold: float) -> list[int]:
        clusters = linker.clustering.cluster_pairwise_predictions_at_threshold(predictions, threshold)
        frame = clusters.as_pandas_dataframe()
        label = dict(zip(frame["id"], frame["cluster_id"]))
        codes = {c: k for k, c in enumerate(sorted(set(map(str, label.values()))))}
        return [codes[str(label[i])] for i in range(len(data.names))]

    return cluster_at, model


def run_splink(test: Split, train: Split) -> list[int]:
    """Splink (Fellegi-Sunter, trained without labels by EM) on parsed columns.

    The model is trained by EM on the training companies and then applied,
    unchanged, to the test companies. Labels are used only to pick the
    threshold, as for every other method.
    """
    cluster_train, model = _splink(train)
    threshold = pick_threshold(cluster_train, train)
    cluster_test, _ = _splink(test, model)
    return cluster_test(threshold)


def run_dedupe(test: Split, train: Split, n_labels: int = 400) -> list[int]:
    """Dedupe (learned blocking and scoring) trained on labelled pairs."""
    import dedupe

    def records(data: Split) -> dict[int, dict]:
        return {
            i: {
                "core": p.core or "_",
                "country": p.country,
                "legal_form": p.legal_form.form if p.legal_form else None,
            }
            for i, p in enumerate(data.parsed)
        }

    fields = [
        dedupe.variables.String("core"),
        dedupe.variables.Exact("country", has_missing=True),
        dedupe.variables.Exact("legal_form", has_missing=True),
    ]
    deduper = dedupe.Dedupe(fields, num_cores=1)
    train_records = records(train)

    rng = random.Random(3)
    matches = sorted(train.truth)
    rng.shuffle(matches)
    # Non-matches that look alike, as active learning would show a person.
    # Too few of them and Dedupe's grid search flattens every score.
    near = sorted(blocking.combined(blocking.Prepared(train.names)) - train.truth)
    rng.shuffle(near)
    labels = {
        "match": [(train_records[i], train_records[j]) for i, j in matches[:n_labels]],
        "distinct": [(train_records[i], train_records[j]) for i, j in near[:n_labels]],
    }
    # Labels go in as a training file: that is Dedupe's documented way to
    # train without its interactive console, and it adds the labelled records
    # to the sample. mark_pairs() only accepts records already in the sample.
    import io
    import json

    training_file = io.StringIO(json.dumps(labels))
    deduper.prepare_training(train_records, training_file=training_file, sample_size=5000)
    deduper.train(recall=0.95)

    def cluster_at(data: Split, recs: dict[int, dict]) -> Callable[[float], list[int]]:
        # Score every candidate pair once, then cluster at each threshold.
        scores = deduper.score(deduper.pairs(recs))

        def run(threshold: float) -> list[int]:
            label = list(range(len(data.names)))
            for k, (ids, _) in enumerate(deduper.cluster(scores, threshold)):
                for i in ids:
                    label[i] = len(data.names) + k
            return label
        return run

    threshold = pick_threshold(cluster_at(train, train_records), train)
    return cluster_at(test, records(test))(threshold)


METHODS: dict[str, Callable[[Split, Split], list[int]]] = {
    "splink": run_splink,
    "dedupe": run_dedupe,
    "ours_strings": lambda te, tr: ours(te, tr, []),
    "ours_strings_cc": lambda te, tr: ours(te, tr, [], clustering="components"),
    "ours_bge": lambda te, tr: ours(te, tr, ["bge_small_en"]),
    "ours_multilingual": lambda te, tr: ours(te, tr, ["multilingual_minilm"]),
    "ours_both": lambda te, tr: ours(te, tr, ["bge_small_en", "multilingual_minilm"]),
}


def markdown(results: list[dict]) -> str:
    lines = [
        "| Method | Precision | Recall | F1 | Recall, hard pairs | B-cubed F1 | Seconds |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| `{r['method']}` | {r['precision']:.1%} | {r['recall']:.1%} | {r['f1']:.1%} "
            f"| {r['recall_hard']:.1%} | {r['bcubed_f1']:.1%} | {r['seconds']:.0f} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--test", type=int, default=10000, help="test companies")
    parser.add_argument("--train", type=int, default=3000, help="training companies")
    parser.add_argument("--methods", nargs="*", default=["splink", "dedupe", "ours_strings"])
    args = parser.parse_args(argv)

    test, train = split(args.test, args.train)
    print(
        f"test: {len(test.names)} names, {len(test.truth)} true pairs, {len(test.hard)} hard; "
        f"train: {len(train.names)} names",
        file=sys.stderr,
    )
    results = []
    for name in args.methods:
        start = time.perf_counter()
        labels = METHODS[name](test, train)
        row = {"method": name, "test_names": len(test.names), **evaluate(labels, test)}
        row["seconds"] = round(time.perf_counter() - start, 1)
        results.append(row)
        print(f"  {name}: {row}", file=sys.stderr)

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    out = RESULTS if args.test == 10000 else RESULTS.with_name(f"matching_test{args.test}.csv")
    # Keep rows for methods not run this time, so methods can run one by one.
    merged = {r["method"]: r for r in csv.DictReader(out.open())} if out.exists() else {}
    merged.update({r["method"]: r for r in results})
    rows = list(merged.values())
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(markdown(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
