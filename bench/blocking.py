"""Measure blocking: how many true matches survive, and how much work is saved.

Blocking picks which pairs of names a matcher compares at all. A true match
that blocking drops is lost for good: no model downstream ever sees it.

For each method this reports:

- recall: true pairs kept / all true pairs (also called pair completeness);
- reduction: 1 - candidate pairs / all possible pairs;
- candidates: number of pairs the matcher must compare;
- seconds: wall time on one thread.

Run:

    python bench/blocking.py                       # full data set
    python bench/blocking.py --sample 5000         # quick check

Writes bench/results/blocking.csv and prints a Markdown table.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import random
import sys
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Callable, Iterable

from supplier_name_match.parse import _fold, parse_company_name

HERE = Path(__file__).parent
DATA = HERE / "data" / "wikidata_lei_names.csv"
RESULTS = HERE / "results" / "blocking.csv"

Pair = tuple[int, int]


# ---------------------------------------------------------------- data


def load(path: Path = DATA, sample: int | None = None, seed: int = 7) -> tuple[list[str], list[str]]:
    """Return (names, entity ids). Drops names that are not in Latin script.

    ``sample`` keeps that many companies (not names), so every true pair of a
    kept company stays in the sample.
    """
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    rows = [r for r in rows if _mostly_latin(r["name"])]
    if sample:
        ids = sorted({r["lei"] for r in rows})
        keep = set(random.Random(seed).sample(ids, min(sample, len(ids))))
        rows = [r for r in rows if r["lei"] in keep]
    return [r["name"] for r in rows], [r["lei"] for r in rows]


def _mostly_latin(name: str) -> bool:
    letters = [c for c in name if c.isalpha()]
    if not letters:
        return False
    # Accented Latin letters fold to ASCII; other scripts fold to nothing.
    folded = sum(c.isalpha() for c in "".join(_fold(name)))
    return folded >= 0.8 * len(letters)


def true_pairs(ids: list[str]) -> set[Pair]:
    groups: dict[str, list[int]] = defaultdict(list)
    for i, entity in enumerate(ids):
        groups[entity].append(i)
    return {p for members in groups.values() for p in combinations(members, 2)}


# ---------------------------------------------------------------- keys


def _blocks_to_pairs(blocks: dict[str, list[int]], cap: int | None = None) -> set[Pair]:
    pairs: set[Pair] = set()
    for members in blocks.values():
        if len(members) < 2 or (cap and len(members) > cap):
            continue
        pairs.update(combinations(sorted(set(members)), 2))
    return pairs


def _key_blocking(keys: Iterable[Iterable[str]], cap: int | None = None) -> set[Pair]:
    blocks: dict[str, list[int]] = defaultdict(list)
    for i, record_keys in enumerate(keys):
        for key in set(record_keys):
            if key:
                blocks[key].append(i)
    return _blocks_to_pairs(blocks, cap)


def _grams(text: str, q: int = 3) -> set[str]:
    padded = f" {text} "
    return {padded[i : i + q] for i in range(len(padded) - q + 1)}


class Prepared:
    """Parse every name once; methods read from here."""

    def __init__(self, names: list[str]):
        self.names = names
        self.raw_tokens = [_fold(n) for n in names]
        self.parsed = [parse_company_name(n) for n in names]
        self.cores = [p.core for p in self.parsed]


# ---------------------------------------------------------------- methods


def first_word_raw(d: Prepared) -> set[Pair]:
    """The common set-up: block on the first word of the name as written."""
    return _key_blocking([t[:1] for t in d.raw_tokens])


def first_word_core(d: Prepared) -> set[Pair]:
    """First word of the parsed core name (legal form and country removed)."""
    return _key_blocking([c.split()[:1] for c in d.cores])


def token_core(d: Prepared, cap: int = 100) -> set[Pair]:
    """Any shared core word; words in more than ``cap`` names are skipped."""
    return _key_blocking([c.split() for c in d.cores], cap=cap)


def qgram_topk(d: Prepared, k: int = 10, q: int = 3, max_df: float = 0.01) -> set[Pair]:
    """For each name, keep the k names that share the most rare 3-grams."""
    grams = [_grams(c, q) for c in d.cores]
    index: dict[str, list[int]] = defaultdict(list)
    for i, gs in enumerate(grams):
        for g in gs:
            index[g].append(i)
    limit = max(2, int(max_df * len(grams)))
    pairs: set[Pair] = set()
    for i, gs in enumerate(grams):
        counts: dict[int, int] = defaultdict(int)
        for g in gs:
            postings = index[g]
            if len(postings) > limit:
                continue
            for j in postings:
                if j != i:
                    counts[j] += 1
        best = sorted(counts.items(), key=lambda kv: -kv[1])[:k]
        pairs.update((min(i, j), max(i, j)) for j, _ in best)
    return pairs


def minhash_lsh(d: Prepared, bands: int = 16, rows: int = 2, q: int = 3) -> set[Pair]:
    """MinHash over core 3-grams, then banded LSH."""
    n_hash = bands * rows
    seeds = [s.to_bytes(4, "little") for s in range(n_hash)]
    keys: list[list[str]] = []
    for core in d.cores:
        gs = [g.encode() for g in _grams(core, q)] or [b""]
        sig = [
            min(int.from_bytes(hashlib.blake2b(g, digest_size=8, salt=s).digest(), "little") for g in gs)
            for s in seeds
        ]
        keys.append([f"{b}:{sig[b * rows:(b + 1) * rows]}" for b in range(bands)])
    return _key_blocking(keys, cap=200)


def acronym(d: Prepared) -> set[Pair]:
    """Initials of a multi-word core against a one-word core: "ibm"."""
    keys = []
    for parsed in d.parsed:
        own = [parsed.acronym]
        if len(parsed.core.split()) == 1:
            own.append(parsed.core.replace(" ", ""))
        keys.append(own)
    return _key_blocking(keys, cap=100)


def combined(d: Prepared) -> set[Pair]:
    """qgram_topk + token_core + acronym."""
    return qgram_topk(d) | token_core(d) | acronym(d)


METHODS: dict[str, Callable[[Prepared], set[Pair]]] = {
    "first_word_raw": first_word_raw,
    "first_word_core": first_word_core,
    "token_core": token_core,
    "qgram_topk": qgram_topk,
    "minhash_lsh": minhash_lsh,
    "acronym": acronym,
    "combined": combined,
}


# ---------------------------------------------------------------- run


def run(names: list[str], ids: list[str], methods: Iterable[str]) -> list[dict]:
    truth = true_pairs(ids)
    total = len(names) * (len(names) - 1) // 2
    start = time.perf_counter()
    prepared = Prepared(names)
    parse_seconds = time.perf_counter() - start
    # Hard pairs: the parsed core names still differ ("IBM" vs
    # "International Business Machines"). Easy pairs differ only in case,
    # punctuation, legal form or country word.
    hard = {(i, j) for i, j in truth if prepared.cores[i] != prepared.cores[j]}
    results = []
    for name in methods:
        start = time.perf_counter()
        pairs = METHODS[name](prepared)
        seconds = time.perf_counter() - start + parse_seconds
        kept = len(pairs & truth)
        results.append({
            "method": name,
            "names": len(names),
            "companies": len(set(ids)),
            "true_pairs": len(truth),
            "candidates": len(pairs),
            "recall": round(kept / len(truth), 4) if truth else 0.0,
            "hard_pairs": len(hard),
            "recall_hard": round(len(pairs & hard) / len(hard), 4) if hard else 0.0,
            "reduction": round(1 - len(pairs) / total, 6) if total else 0.0,
            "precision": round(kept / len(pairs), 4) if pairs else 0.0,
            "seconds": round(seconds, 2),
        })
        print(f"  {name}: recall {results[-1]['recall']:.3f} hard {results[-1]['recall_hard']:.3f}", file=sys.stderr)
    return results


def markdown(results: list[dict]) -> str:
    lines = [
        "| Method | Recall, all pairs | Recall, hard pairs | Reduction | Candidate pairs | Seconds |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| `{r['method']}` | {r['recall']:.1%} | {r['recall_hard']:.1%} | {r['reduction']:.4%} "
            f"| {r['candidates']:,} | {r['seconds']:.1f} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sample", type=int, help="keep this many companies")
    parser.add_argument("--methods", nargs="*", default=list(METHODS))
    args = parser.parse_args(argv)

    names, ids = load(sample=args.sample)
    print(f"{len(names)} names, {len(set(ids))} companies", file=sys.stderr)
    results = run(names, ids, args.methods)
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    out = RESULTS if not args.sample else RESULTS.with_name(f"blocking_sample{args.sample}.csv")
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(markdown(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
