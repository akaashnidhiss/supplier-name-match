# supplier-name-match

This tool finds supplier names that are the same company. It parses each name
into its parts, groups likely matches, and asks an LLM to decide only the
unclear groups. The LLM must pick one of the input names. It cannot invent one.

It also remembers what a person decided, so the next run costs less.

## Parse a company name

```bash
pip install -e .
supplier-name-match parse "ACME Holdings (UK) Ltd." "Bosch GmbH & Co. KG"
```

```json
{"raw": "ACME Holdings (UK) Ltd.", "core": "acme", "legal_form": "ltd", "legal_form_name": "Private limited company", "country": "GB", "countries": ["GB"], "descriptors": ["holdings"]}
{"raw": "Bosch GmbH & Co. KG", "core": "bosch", "legal_form": "gmbh co kg", "legal_form_name": "GmbH und Compagnie Kommanditgesellschaft", "country": null, "countries": ["DE", "AT"], "descriptors": []}
```

From Python:

```python
from supplier_name_match import parse_company_name

p = parse_company_name("Tata Consultancy Services Pvt. Ltd.")
p.core          # 'tata consultancy'
p.legal_form    # LegalForm(form='pvt ltd', countries=('IN', 'PK'), name='Private limited company')
p.descriptors   # ('services',)
```

Legal forms are in [`legal_forms.csv`](src/supplier_name_match/data/legal_forms.csv),
one row per form. It covers the UK, US, France, Germany, Norway and India in
full, and common forms in 27 more countries. To add a country, add rows.

## Blocking loses matches before any model runs

Blocking picks which pairs a matcher compares. On 79,907 company names from
Wikidata, labelled by LEI, blocking on the first word keeps 90% of true pairs.
It keeps only 39% of the hard pairs, where the core names differ.

| Method | Recall, all pairs | Recall, hard pairs | Candidate pairs |
|---|---:|---:|---:|
| First word of the name | 90.0% | 39.3% | 511,775 |
| Shared core word | 92.3% | 58.1% | 933,157 |
| Rare 3-grams, top 10 | 91.2% | 63.5% | 646,432 |
| MinHash LSH | 93.6% | 61.2% | 6,137,523 |
| **Combined** | **95.0%** | **70.3%** | 1,847,691 |

The method, the data and how to reproduce it are in [docs/benchmark.md](docs/benchmark.md).

## Match a list of names

```
                        ┌──────────────────────────────┐
                        │   golden store               │
                        │   entity name → recorded     │
                        │   names it has resolved      │
                        └───────┬──────────────▲───────┘
                                │ recall       │ promote
                                ▼              │
raw names ──▶ normalize ──▶ recall ──▶ cluster ──▶ judge ──▶ resolved output
                              │                      │
                              │ hit                  │ unsure
                              ▼                      ▼
                        (no inference)         review.csv ──▶ a human fills
                                                    ▲          in the answer
                                                    └──────────────┘
                                              read as truth on the next run
```

## The problem

Raw string matching fails on business entities, and so does naive embedding.
`Schneider Energy` and `Chevron Energy` are different companies, but embed the
raw strings and `Energy` dominates the vector — the sector word is the longest
shared signal, so unrelated vendors collapse into one cluster. Meanwhile
`Schneider Electric SE`, `SCHNEIDER ELECTRIC INDUSTRIES SAS` and
`Schneider Electric Solutions Ltd` are one company wearing three legal suffixes.

So the fix is not a bigger model. It is stripping the noise *before* the
vector is computed, then spending inference only where the remaining distance
is genuinely ambiguous.

## The loop

Most pipelines that use an LLM to normalize entities pay full price on every
run. This one pays for what is *new*:

1. **A run writes what it could not decide** to `review.csv`, with the
   `canonical` column blank.
2. **A person fills that column in.** In this repo that is a spreadsheet; in a
   deployment it is the table the review UI writes to.
3. **The next run reads that file first** and writes those rows into the golden
   store as verified truth, before it does anything else.

A name a human has answered is never sent to a model again. The golden store
is the memory:

```json
{
  "entity_name": "Schneider Electric SE",
  "recorded_names": ["schneider electric", "schneider electric systems usa"],
  "confidence": 0.95,
  "verified_by_human": true
}
```

Run the demo twice and watch the second run cost nothing:

```bash
pip install -e .
supplier-name-match resolve --input examples/suppliers.csv --workspace .workspace
supplier-name-match resolve --input examples/suppliers.csv --workspace .workspace
```

| | run 1 | run 2 |
|---|---|---|
| judge calls | 5 | **0** |
| embeddings computed | 8 | **0** |
| deflection rate | 0.00 | **1.00** |

The store it built is meant to be read without opening the code:

```
ABB Ltd                    <- ['A.B.B. Group Holdings', 'ABB Ltd']
Chevron Products Company   <- ['CHEVRON U.S.A. INC.', 'Chevron Energy Solutions LLC',
                               'Chevron Products Company']
Schneider Electric SE      <- ['SCHNEIDER ELECTRIC INDUSTRIES SAS', 'Schneider Electric SE',
                               'Schneider Electric Solutions Ltd']
Schneider Energy Inc       <- ['Schneider Energy Inc']
```

`Schneider Electric` and `Schneider Energy` stayed apart, which is the point of
normalizing before embedding.

## Identity is the raw name, not the normalized one

The recorded names are the names **as they arrived**, matched
case-insensitively. That is deliberate, and it is the one place where using
the normalized form would be a correctness bug rather than an optimization.

`Acme Energy Inc` and `Acme Solutions Ltd` both reduce to `acme`. Key identity
on the reduced form and an exact lookup for one confidently returns the other —
a wrong answer at full confidence, with nothing in the output to show why.
Names carrying digits (`3M`, `123 Consulting`) collide the same way once
enough is stripped.

So the two jobs are kept apart:

| | used for | keyed on |
|---|---|---|
| `recorded_names` | identity, exact recall | the raw name, case-insensitive |
| `vectors` | clustering, fuzzy recall, the ingestion guard | the normalized form |

Normalization earns its place in vector space, where stripping shared
boilerplate is what makes the remaining distance meaningful. It has no business
deciding identity.

The same reasoning runs through the judge: it is given the **raw** names, legal
forms and descriptors included, because that is the evidence it needs. And when
several spellings merge only because normalization stripped what told them
apart, that merge is still put to the judge rather than taken silently. It is
why run 1 above makes 5 judge calls rather than 1 — normalization proposes,
the judge decides.

## Guarding the write path

The loop has one failure it cannot detect after the fact: **the same company
admitted twice under two names.** A reviewer who has never seen the existing
record validates `PWC` as an entity while `PricewaterhouseCoopers` is already
on file. Now two records accumulate aliases independently, and nothing
downstream can say which is right.

So validation is checked *before* it is admitted. Every proposed entity name is
compared against the entities already in the store; a close match is refused
and returned to a human with the record it appears to duplicate:

```
proposed entity 'Schneider Electrics' resembles existing entity
'Schneider Electric' at 0.984; confirm they are distinct before
admitting a second entity
```

Recall asks *"which entity is this name?"*. This asks the opposite —
*"is this 'new' entity one we already have?"* — and it is the reason the loop
can accept human input without drifting.

## Design decisions

**Cluster loosely, judge strictly.** Clustering proposes; it decides nothing.
A false merge it proposes is caught downstream, because the judge may split one
cluster into several entities. A true match it drops is invisible and
permanent. So the cluster bar sits at 0.62 and the recall bar at 0.93 —
answering from memory has to be a stricter test than proposing a merge, and the
definition refuses to construct if it isn't.

**Recall is a ladder, cheapest rung first.** An exact, case-insensitive match
against a recorded name needs no vector at all, so a fully warm run never calls
the embedder. Only misses get embedded and checked against entity centroids —
and a name that arrives by that fuzzy rung is then recorded, so the next run
answers it on the cheap rung. Only what survives both gets clustered.

**The judge selects, it never invents.** A canonical name must be one of the
input names, enforced by a Pydantic `model_validator`. That turns hallucination
from a semantic problem into a mechanical validation error.

This is also why a provider's structured-output mode is not sufficient on its
own. A JSON schema guarantees *shape* — right keys, right types. It cannot
express "`canonical` must be one of the names I just sent you", because that
constraint depends on the request. So `JudgeResponse` is passed to the provider
as the response format where supported, **and** re-validated locally with the
allowed names in the validation context. The two catch different things.

**Bad output gets one targeted repair, then abstains.** Pydantic's error trace
goes back with the malformed payload:

```
assignments.0.confidence: Input should be a valid number, unable to parse string as a number
assignments.0.canonical: 'Acme Corporation Inc' is not one of the input names;
  canonical must be selected from the input, never invented
```

Naming the violation fixes far more reliably than re-asking the original
question. A second failure abstains to the review file. The workflow never
falls back to a guess, because a confident wrong merge costs a record that
every later run inherits, while an abstention costs one review row.

**Resolution depth is a parameter, not a constant.** `Schneider Electric
Industries` and `Schneider Electric SE` are one entity for spend consolidation
and two for benchmarking. `--depth PARENT` rolls divisions up; `OPERATING_UNIT`
keeps them apart. A workflow that hardcodes one is wrong for half its callers.

**Changing the rules starts a fresh scope.** Records are keyed by
`definition@version`. Bump the version — new noise tokens, a different depth —
and old answers are not inherited, because the rules that produced them no
longer apply.

## Evaluation: why 96% accuracy can be a bad run

Plain accuracy is the wrong metric when errors have unequal cost. Classify
9,999 small line items correctly and misfile one $15M IT contract as office
supplies, and you score 99.99% while the client's category baseline is wrong by
$15M.

`test_one_large_error_sinks_weighted_accuracy_while_plain_accuracy_holds`
pins exactly that shape: 999 correct \$50 rows and one wrong \$15M row scores
`accuracy 0.999` and `weighted_accuracy 0.003`.

So every mention carries a business weight, and the CI gate runs on the
weighted number:

```bash
supplier-name-match evaluate --input examples/suppliers.csv \
  --truth examples/truth.csv --min-weighted-accuracy 0.95
```

```json
{ "accuracy": 0.8667, "weighted_accuracy": 0.9012, "errors": 2,
  "largest_error": { "raw": "Siemens Energy Global GmbH", "weight": 2750000.0,
                     "got": "Siemens AG" } }
```

```
FAIL weighted_accuracy=0.9012 < 0.9500
```

That is the offline double failing the gate, and it should. Both misses need
world knowledge it does not have — that `Siemens Energy Global` is a separate
listed company from `Siemens AG`, and that `Aktiengesellschaft` is what `AG`
abbreviates. The gap between this and 1.0 is what a real model is being paid
to close, and the gate is what stops the difference shipping unnoticed.

The gap between the two accuracy numbers is what to watch. When weighted
accuracy trails plain accuracy, the errors are concentrated in the rows that
matter and the average is hiding them.

## Where this sits in a real system

This repository is the resolution logic, not the topology. Each step is a pure
function of its input and the store, so the sequence in `workflow.py` is one
way to run it — the way that makes it testable — not the only way.

| Step | In this repo | In a deployment |
|---|---|---|
| normalize, cluster | in-process | batch job over the spend extract |
| embed, judge | provider port | hosted embedding + chat deployments |
| golden store | `golden_store.json` | shared table + vector index |
| review file | `review.csv` | the table the review UI writes to |
| orchestration | one CLI call | queue-driven workers, one per step |

The two pieces of shared state — the golden store and the review table — are
what the workers coordinate through. Everything else is stateless.

## Providers

Both ports default to something runnable offline so the demo needs no key.

- **Embeddings.** `HashingEmbedder` (default) is character n-gram hashing:
  deterministic, no network, real lexical signal. It knows nothing about the
  world, so `IBM` and `International Business Machines` stay apart under it.
  `OpenAIEmbedder` swaps in and changes nothing else.
- **Judge.** `--judge openai` calls a real model. `--judge fake` uses the
  deterministic double in `tests/fakes.py`, which matches on token overlap
  only. It is a test double, not a fallback — the library ships no stand-in of
  its own, and the workflow will never silently substitute one for a model.

The honest limits of the offline path are pinned as tests, not hidden:
`test_lexically_distant_duplicates_need_a_semantic_embedder` asserts that the
hashing embedder *fails* to catch `PWC` / `PricewaterhouseCoopers`, so the gap
is documented rather than discovered.

## Documentation

- [Architecture](docs/architecture.md) — the three responsibilities, what each
  stage may and may not decide, the cost model, and how it maps to a
  queue-driven deployment.
- [Failure modes](docs/failure-modes.md) — twelve ways entity resolution goes
  wrong at scale, the guard for each, and a closing section on what this
  design does *not* protect against.
- [Design notes](docs/design-notes.md) — each decision with the failure that
  motivated it and what it costs — including the bugs the test suite
found while this was being written: singletons never being remembered, dotted
legal forms like `S.A.` never matching, a name/vector desync that would have
corrupted recall silently, and identity keyed on the lossy normalized form.

## Layout

```
src/supplier_name_match/
  model.py         mentions, resolutions, run report
  definition.py    the injected domain contract: noise, depth, thresholds
  parse.py         company name -> core, legal form, country, descriptors
  normalize.py     deterministic cleaning
  embedding.py     provider port + offline hashing embedder
  cluster.py       single-linkage grouping over the similarity graph
  judge.py         Pydantic response contract, repair ladder, abstention
  golden.py        the memory, and the ingestion guard
  corrections.py   the review file
  evaluation.py    weighted accuracy and the CI gate
```

One dependency, `pydantic`. `pip install -e ".[dev]" && pytest` — 83 tests,
covering the parser, the loop, identity, the ingestion guard, the repair ladder and the
weighted gate.
