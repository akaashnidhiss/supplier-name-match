"""Download company names from Wikidata for the benchmark.

Each row is one name of one company. Every company has an LEI (Legal Entity
Identifier, ISO 17442), so names that share an LEI are the same legal entity.
The names are the English label (the common name) and the official names
(Wikidata property P1448, the legal name in its own language).

Wikidata data is CC0. Run:

    python bench/fetch_wikidata.py

Output: bench/data/wikidata_lei_names.csv
"""

from __future__ import annotations

import csv
import io
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ENDPOINT = "https://query.wikidata.org/sparql"
USER_AGENT = "supplier-name-match-bench/0.1"
OUT = Path(__file__).parent / "data" / "wikidata_lei_names.csv"

QUERY = """
SELECT ?item ?lei ?country ?name ?kind ?lang WHERE {
  ?item wdt:P1278 ?lei .
  OPTIONAL { ?item wdt:P17 ?c . ?c wdt:P297 ?country . }
  {
    ?item rdfs:label ?name . FILTER(LANG(?name) = "en")
    BIND("label" AS ?kind) BIND("en" AS ?lang)
  } UNION {
    ?item wdt:P1448 ?name .
    BIND("official" AS ?kind) BIND(LANG(?name) AS ?lang)
  }
}
"""


def fetch() -> list[dict[str, str]]:
    body = urllib.parse.urlencode({"query": QUERY}).encode()
    request = urllib.request.Request(
        ENDPOINT, data=body, method="POST",
        headers={"Accept": "text/csv", "User-Agent": USER_AGENT,
                 "Content-Type": "application/x-www-form-urlencoded"},
    )
    try:  # Some Python installs ship no CA bundle; certifi fills the gap.
        import certifi
        context = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        context = ssl.create_default_context()
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=300, context=context) as response:
                text = response.read().decode("utf-8")
            return list(csv.DictReader(io.StringIO(text)))
        except urllib.error.HTTPError as error:
            if error.code not in (429, 502, 503, 504) or attempt == 4:
                raise
            wait = int(error.headers.get("Retry-After") or 60 * (attempt + 1))
            print(f"HTTP {error.code}; waiting {wait} s", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError("unreachable")


def main() -> int:
    rows = fetch()
    seen: set[tuple[str, str]] = set()
    out: list[dict[str, str]] = []
    for row in rows:
        qid = row["item"].rsplit("/", 1)[-1]
        name = " ".join(row["name"].split())
        key = (row["lei"], name.casefold())
        if not name or key in seen:
            continue
        seen.add(key)
        out.append({
            "lei": row["lei"], "qid": qid, "country": row.get("country", ""),
            "name": name, "kind": row["kind"], "lang": row["lang"],
        })
    out.sort(key=lambda r: (r["lei"], r["kind"], r["name"]))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    print(f"{len(out)} names, {len({r['lei'] for r in out})} companies -> {OUT}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
