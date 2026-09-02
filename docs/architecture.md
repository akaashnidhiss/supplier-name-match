# Architecture

## What this repository is

The resolution logic, as a library. Not a deployment, not a service, not an
orchestrator. Every step is a pure function of its arguments and two pieces of
shared state, which is what makes the sequence in `workflow.py` one valid way
to run it rather than the only one.

## Three responsibilities, kept apart

### The runtime

`normalize`, `cluster`, `judge`, `evaluation`, `workflow`. Holds no opinion
about what an entity is. It cannot name a legal form, does not know that
`Energy` is usually a descriptor, and has no view on whether a division should
roll up into its parent. It executes.

### The definition

`ResolutionDefinition` carries everything that encodes domain meaning: the
noise vocabulary, the merge depth, the four thresholds. It is versioned and
content-fingerprinted, and it is supplied by the caller. `definitions/supplier.py`
is one instance shipped so the repository runs; in a deployment the noise
vocabulary comes from a table and is extended per client and per language
without touching the runtime.

The split matters because the same code has to serve callers who disagree.
Spend consolidation wants divisions merged into parents; benchmarking wants
them kept apart. Neither is more correct, so neither is hardcoded.

### The host

Storage, scheduling, the review UI, provider credentials. `GoldenStore` and the
review file are the reference implementations — JSON and CSV, so state is
readable with `cat`. A deployment substitutes a table and a vector index behind
the same four methods the workflow calls: `recall`, `promote`, `apply_review`,
`save`.

## Flow

```
                        ┌──────────────────────────────┐
                        │   golden store               │
                        │   entity name → the names    │
                        │   that resolved to it        │
                        └───────┬──────────────▲───────┘
                        recall  │              │  promote
                                ▼              │
raw names ──▶ normalize ──▶ recall ──▶ cluster ──▶ judge ──▶ resolved output
                              │                      │
                        hit   │                      │  unsure
                              ▼                      ▼
                       (no inference)          review.csv ──▶ a person
                                                    ▲          answers it
                                                    └──────────────┘
                                              read as truth next run
```

## What each stage may and may not decide

| Stage | May decide | May not |
|---|---|---|
| `normalize` | what text goes into a vector | identity |
| `recall` | that a name is already known | that two unknown names match |
| `cluster` | which names are worth comparing | that they are the same entity |
| `judge` | which input name is the entity | invent a name not in the input |
| `promote` | what enters memory | overwrite a human decision |

Read downward, the authority narrows and the cost rises. Read upward, every
stage can be overruled by the one below it, and all of them by a person.

## State

Two things persist. Everything else is derived and can be thrown away.

**The golden store** holds entities. Each record keeps `recorded_names` — the
input names as they arrived, matched case-insensitively — and `vectors`, keyed
by normalized form. These are deliberately separate. Identity must be exact,
because an exact lookup is the cheapest and most-travelled path in the system
and a wrong answer there is silent. Vectors may be lossy, because their job is
to make similarity meaningful, and stripping shared boilerplate is how that
happens.

**The review file** holds the names a person has been asked about, some of
which are answered. It is append-only. A run adds rows with `canonical` blank
and never rewrites existing ones, so a run racing a reviewer cannot destroy
their work.

## Trust boundaries

- **Model output is untrusted.** The response is parsed into `JudgeResponse`;
  bounds come from `Field` constraints and the selection-not-invention rule from
  a `model_validator` carrying the sent names as context. A response that fails
  twice is abstained, never guessed at. Where the provider supports structured
  output the same model is sent as the response format, but local validation
  still runs, because the provider can only enforce shape.
- **Human input is trusted but not unexamined.** A reviewer's answer outranks
  any model output permanently. It is still checked against existing entities
  first, because a reviewer cannot see the whole store and may create a
  duplicate entity without knowing it.
- **The definition is trusted code.** It is not derived from data and not
  editable by a model.

## Cost model

An exact recall costs nothing. A vector recall costs one embedding. A judged
cluster costs one or two model calls. So the shape of a run is governed by how
much is new, not how much was submitted, and every path is designed to fall
back to the cheaper rung on the next run:

- a vector hit records the raw spelling, so it becomes an exact hit
- a judged decision is promoted, so it becomes an exact hit
- a singleton is promoted, so it becomes an exact hit

This is why a warm run over the demo computes zero embeddings and makes zero
model calls, and why the store grows roughly with distinct input spellings.

## Deployment mapping

| Step | Here | In a deployment |
|---|---|---|
| normalize, cluster | in-process | batch job over the spend extract |
| embed, judge | provider port | hosted embedding and chat deployments |
| golden store | `golden_store.json` | shared table plus a vector index |
| review file | `review.csv` | the table the review UI writes to |
| orchestration | one CLI call | queue-driven workers, one per step |

The workers coordinate through the store and the review table. Nothing else is
shared, and no step holds state between invocations.
