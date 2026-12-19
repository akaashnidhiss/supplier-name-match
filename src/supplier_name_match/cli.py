"""Command line entry point.

    resolve   run the workflow over a CSV of entity mentions
    evaluate  score a run against labelled truth, and gate on weighted accuracy

Run `resolve` twice over the same data: the second run reports a higher
deflection rate and fewer judge calls, because the first run's answers are now
in the golden store.

The judge provider is chosen with `--judge`. `openai` calls a real model and
needs `OPENAI_API_KEY`; `fake` uses the deterministic test double from
`tests/fakes.py` so the demo runs with no key and no network.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from .corrections import pending_count
from .definition import Depth
from .definitions.supplier import supplier_definition
from .evaluation import score
from .model import Mention
from .judge import OpenAIJudge
from .workflow import run_once


def _read_mentions(path: Path, name_column: str, weight_column: str | None) -> list[Mention]:
    mentions: list[Mention] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for index, row in enumerate(csv.DictReader(handle), start=1):
            raw = (row.get(name_column) or "").strip()
            if not raw:
                continue
            weight = 1.0
            if weight_column and row.get(weight_column):
                try:
                    weight = float(str(row[weight_column]).replace(",", ""))
                except ValueError:
                    weight = 1.0
            mentions.append(
                Mention(
                    mention_id=(row.get("mention_id") or f"M{index:04d}").strip(),
                    raw=raw,
                    weight=weight,
                )
            )
    return mentions


def _judge_provider(name: str, definition):
    """Resolve the --judge choice to a provider.

    The fake lives in the test package, not in the library: it is a test
    double, not a fallback, and the workflow must never silently substitute it
    for a model at runtime.
    """
    if name == "openai":
        return OpenAIJudge()
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
    from tests.fakes import FakeJudge

    return FakeJudge(definition)


def resolve_command(args: argparse.Namespace) -> int:
    definition = supplier_definition(
        depth=Depth(args.depth), protect_ambiguous=args.protect_ambiguous
    )
    mentions = _read_mentions(Path(args.input), args.name_column, args.weight_column)
    if not mentions:
        print(f"no rows with a non-empty {args.name_column!r} column", file=sys.stderr)
        return 2

    workspace = Path(args.workspace)
    review_path = workspace / "review.csv"
    result, added = run_once(
        mentions,
        definition,
        _judge_provider(args.judge, definition),
        store_path=workspace / "golden_store.json",
        review_path=review_path,
    )

    output = workspace / "resolved.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["mention_id", "raw", "normalized", "canonical", "confidence", "decision", "rationale"]
        )
        for item in result.resolutions:
            writer.writerow(
                [
                    item.mention_id, item.raw, item.normalized, item.canonical,
                    f"{item.confidence:.3f}", item.decision.value, item.rationale,
                ]
            )

    print(json.dumps(result.report.summary(), indent=2))
    print(f"\nresolved      -> {output}")
    print(f"review        -> {review_path} (+{added} new, {pending_count(review_path)} awaiting a human)")
    print(f"golden store  -> {workspace / 'golden_store.json'} ({len(result.store)} records)")
    return 0


def evaluate_command(args: argparse.Namespace) -> int:
    definition = supplier_definition(depth=Depth(args.depth))
    mentions = _read_mentions(Path(args.input), args.name_column, args.weight_column)

    truth: dict[str, str] = {}
    with Path(args.truth).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            truth[(row["raw"] or "").strip()] = (row["canonical"] or "").strip()

    workspace = Path(args.workspace)
    result, _ = run_once(
        mentions,
        definition,
        _judge_provider(args.judge, definition),
        store_path=workspace / "golden_store.json",
        review_path=workspace / "review.csv",
    )
    card = score(mentions, result.resolutions, truth)
    print(json.dumps(card.summary(), indent=2))

    passed, message = card.gate(min_weighted_accuracy=args.min_weighted_accuracy)
    print(f"\n{message}")
    return 0 if passed else 1


def parse_command(args: argparse.Namespace) -> int:
    from .parse import parse_company_name

    names = args.names or [line.strip() for line in sys.stdin if line.strip()]
    for name in names:
        print(json.dumps(parse_company_name(name).as_dict(), ensure_ascii=False))
    return 0


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="supplier-name-match", description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)

    def shared(target: argparse.ArgumentParser) -> None:
        target.add_argument("--input", required=True, help="CSV of entity mentions")
        target.add_argument("--workspace", default=".workspace", help="where state is kept")
        target.add_argument("--name-column", default="supplier_name")
        target.add_argument("--weight-column", default="spend_usd")
        target.add_argument("--depth", default="PARENT", choices=[item.value for item in Depth])
        target.add_argument(
            "--judge", default="fake", choices=["openai", "fake"],
            help="'openai' calls a real model; 'fake' is the deterministic test double",
        )

    parse = sub.add_parser("parse", help="split company names into core, legal form and country")
    parse.add_argument("names", nargs="*", help="names to parse; reads stdin if none")
    parse.set_defaults(func=parse_command)

    run = sub.add_parser("resolve", help="resolve a CSV of entity mentions")
    shared(run)
    run.add_argument("--protect-ambiguous", action="store_true")
    run.set_defaults(func=resolve_command)

    evaluate = sub.add_parser("evaluate", help="score a run against labelled truth")
    shared(evaluate)
    evaluate.add_argument("--truth", required=True, help="CSV with raw,canonical columns")
    evaluate.add_argument("--min-weighted-accuracy", type=float, default=0.95)
    evaluate.set_defaults(func=evaluate_command)

    return root


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
