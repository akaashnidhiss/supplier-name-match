"""The review file: one table, round-tripped.

The workflow writes rows it could not decide, with `canonical` left blank.
Someone fills that column in. The next run reads the same file and treats every
filled row as truth.

    run 1  ->  review.csv   rows appended with canonical blank
               a reviewer fills in canonical
    run 2  <-  review.csv   filled rows loaded as truth, blanks re-queued

One file, because it is one thing: the set of names a human has been asked
about, some of which have been answered. Here it is a CSV so the state is
readable with `cat`; in a deployment it is the table the review UI writes to
and `load_answered` is a `SELECT ... WHERE canonical IS NOT NULL`.

Rows are never rewritten in place, only appended and re-read, so two runs
racing on the same file cannot destroy a reviewer's work.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .model import ReviewItem

FIELDS = ("raw", "normalized", "canonical", "reason", "candidates", "reviewer", "updated_at")


@dataclass(frozen=True)
class Answer:
    """One reviewed name. Outranks anything a model produced."""

    raw: str
    canonical: str
    reviewer: str = ""


def _read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def load_answered(path: str | Path) -> list[Answer]:
    """Rows a reviewer has filled in. Missing file means none yet.

    A blank `canonical` is a pending question, not an instruction to blank the
    name, so those rows are skipped. The last row for a raw name wins, which
    makes re-reviewing work without anyone deleting the old row.
    """
    latest: dict[str, Answer] = {}
    for row in _read_rows(Path(path)):
        raw = (row.get("raw") or "").strip()
        canonical = (row.get("canonical") or "").strip()
        if raw and canonical:
            latest[raw] = Answer(raw, canonical, (row.get("reviewer") or "").strip())
    return [latest[key] for key in sorted(latest)]


def sync_queue(path: str | Path, items: list[ReviewItem]) -> int:
    """Append newly unresolved names, leaving answered rows untouched.

    Returns the number of rows added. A name already in the file -- answered or
    still pending -- is not asked again.
    """
    target = Path(path)
    existing = _read_rows(target)
    known = {(row.get("raw") or "").strip() for row in existing}
    fresh = [item for item in sorted(items, key=lambda entry: entry.raw) if item.raw not in known]
    if not fresh and existing:
        return 0

    target.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    write_header = not target.exists()
    with target.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if write_header:
            writer.writeheader()
        for item in fresh:
            writer.writerow(
                {
                    "raw": item.raw,
                    "normalized": item.normalized,
                    "canonical": "",
                    "reason": item.reason,
                    "candidates": " | ".join(item.candidates),
                    "reviewer": "",
                    "updated_at": stamp,
                }
            )
    return len(fresh)


def pending_count(path: str | Path) -> int:
    """Rows still waiting on a human."""
    return sum(1 for row in _read_rows(Path(path)) if not (row.get("canonical") or "").strip())
