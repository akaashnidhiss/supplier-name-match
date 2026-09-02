# Design notes

Each note is a decision the implementation makes, the failure that motivates
it, and what it costs. Several were found by the test suite while building
this repository; those are marked.

---

## 1. Normalize before you embed

**Failure.** Embed raw supplier names and shared descriptor words dominate the
vector. `Schneider Energy` and `Chevron Energy` land close together because
`Energy` is the longest signal they share, while `Schneider Electric SE` and
`SCHNEIDER ELECTRIC INDUSTRIES SAS` sit further apart than they should because
the legal suffixes differ.

**Decision.** Strip legal forms, sector descriptors and geography before the
vector is computed. The noise list is data in the definition, not literals in
code, so it extends per client and per language without a release.

**Cost.** Normalization is now load-bearing. Its output is a dictionary key in
the golden store, so any instability in it silently partitions memory. That is
why it has no model, no randomness and no network.

---

## 2. Noise removal must never empty a name

**Failure.** `Global Solutions Ltd` is three noise tokens. Strip them all and
it normalizes to the empty string — as does every other name made entirely of
descriptors. They then all merge into one entity.

**Decision.** If every token is noise, keep the original tokens.

**Cost.** A handful of names keep boilerplate they would ideally lose. That is
strictly better than a bucket of unrelated companies sharing an empty key.

---

## 3. Rejoin punctuated initialisms *(found by a test)*

**Failure.** `test_unicode_folds_to_ascii` failed on `Nestlé S.A.`. Stripping
punctuation turns `S.A.` into two single-character tokens `s a`, which matches
neither the noise token `sa` nor anything else. The same bug kept
`A.B.B. Group Holdings` (`a b b`) from ever matching `ABB Ltd` (`abb`).

**Decision.** Glue runs of consecutive single characters back into one token
after punctuation is stripped.

**Cost.** A name with several genuine standalone initials is joined too
eagerly. Rare, and much cheaper than never matching dotted legal forms — which
are everywhere in European supplier masters.

---

## 4. Cluster loosely, judge strictly

**Failure.** A single threshold has to be both permissive enough to catch true
matches and strict enough to avoid false ones. It cannot be both.

**Decision.** Two thresholds with opposite biases. Clustering proposes at 0.62
and decides nothing; a false merge it proposes is caught downstream because the
judge may split one cluster into several entities. Recall answers from memory
at 0.93, because a wrong recall is a silent error no reviewer ever sees. The
definition refuses to construct if the recall bar is below the cluster bar.

**Cost.** Larger clusters reach the judge, so more tokens per run in a cold
system. This is the trade the golden store is designed to amortize.

---

## 5. Single linkage, and why the judge can split

**Decision.** Grouping is single-linkage union-find over the similarity graph.
Entity aliases form chains — `acme`, `acme corp`, `acme corporation` — that
centroid methods fragment.

**Cost.** Single linkage is the method most prone to chaining two distinct
entities through a bridging name. That is exactly why the judge assigns each
member independently and may return several canonicals for one cluster. The
clustering bias and the judge's freedom to split are one decision, not two.

---

## 6. The judge selects; it never invents

**Failure.** A model asked to produce a canonical name will produce a good one
that appears nowhere in the data. Downstream joins then fail on a name no
source system has ever seen.

**Decision.** The canonical must be one of the input names, enforced by a
Pydantic `model_validator` that reads the sent names from validation context.
Hallucination becomes a mechanical validation error.

Structured-output mode alone does not achieve this: a JSON schema is a
statement about types, and "must be one of the values in my request" is not a
type. The schema is still sent where the provider supports it — it catches
shape errors a round-trip earlier — but the semantic constraint is enforced
locally.

**Cost.** If every spelling in a cluster is poor, the canonical is poor. The
alternative — free generation — is unjoinable, which is worse.

---

## 7. One targeted repair, then abstain

**Failure.** Retrying a failed structured call with the same prompt mostly
reproduces the same malformed output, at full price.

**Decision.** Send the exact validator message back with the payload:
*"assignments[0].canonical 'Acme Corporation Inc' is not one of the input
names."* Naming the violation fixes far more reliably than re-asking. A second
failure abstains the whole cluster to the review queue.

**Cost.** One extra call on the failing path. The workflow never falls back to
a guess: an abstention costs one review row, while a confident wrong merge
costs a record every later run inherits.

---

## 8. Singletons are decisions worth remembering *(found by a test)*

**Failure.** `test_second_run_spends_no_inference` failed. Names with no
neighbour were resolved as their own canonical but never written to the store,
so every run re-embedded them to reach the same answer. In real spend data most
names are singletons, so this was most of the recurring cost.

**Decision.** Promote singletons at full confidence. Recall returns the same
answer, so it is safe.

**Cost.** The store grows roughly with distinct names rather than with merged
entities. Cheap, and it is what makes a warm run compute zero embeddings.

---

## 9. Guard the write path against duplicate entities

**Failure.** The loop's one undetectable error. A reviewer who has not seen the
existing record validates `PWC` as an entity while `PricewaterhouseCoopers` is
already on file. Both records then accumulate aliases independently and nothing
downstream can say which is right.

**Decision.** Check every proposed entity name against existing entities before
admitting it. A match above `collision_threshold` is refused and returned to a
human with the record it appears to duplicate. Recall asks *"which entity is
this name?"*; this asks *"is this 'new' entity one we already have?"*

**Cost.** Genuinely distinct companies with similar names need a human to say
so once. Set the threshold too low and reviewers drown; too high and duplicates
get in. It is deliberately a definition parameter.

---

## 10. Human answers outrank model output, permanently

**Decision.** A reviewed name is stored at confidence 1.0 and its record is
marked verified. Later model output cannot move it. Reassigning an alias
detaches it from the record that wrongly claimed it.

**Cost.** A reviewer mistake is sticky and must be corrected by another
reviewer. That is the right asymmetry: manual effort should compound, not
evaporate at the end of a project.

---

## 11. Changing the rules starts a fresh scope

**Failure.** Change the noise list or the merge depth and old answers were
produced under rules that no longer apply. Silently reusing them is a
correctness bug wearing an optimization's clothes.

**Decision.** Records are keyed by `definition@version`. A version bump does
not inherit.

**Cost.** A rules change means a cold run. Explicit and visible, which is the
point.

---

## 12. Aliases and vectors live in one mapping *(found while writing it)*

**Failure.** The first draft kept aliases in a `set` and vectors in a parallel
`list`, and removed a vector by the alias's index in the *sorted* set — while
vectors were appended in *insertion* order. Removing an alias detached the
wrong vector. Recall would have started returning subtly wrong neighbours with
nothing in the output to indicate why.

**Decision.** One `dict[str, Vector]`. The desynchronization is structurally
impossible rather than merely tested for.

---

## 13. Identity is the raw name; normalization is for vector space only

**Failure.** The first version keyed recorded names on the normalized form.
`Acme Energy Inc` and `Acme Solutions Ltd` both reduce to `acme`, so an exact
lookup for one returned the other at confidence 1.0 — a wrong answer, silently,
on the cheapest and most-travelled path in the system. Names carrying digits
collide the same way once enough is stripped.

**Decision.** Recorded names are the raw inputs, matched case-insensitively.
Vectors stay keyed on the normalized form, because that is where stripping
shared boilerplate does useful work. The judge is given raw names too, since
legal forms and descriptors are evidence it needs.

**Consequence.** Several spellings can now merge purely because normalization
stripped what distinguished them. That merge is a proposal, so it goes to the
judge like any other rather than being taken silently. Cold runs cost more
judge calls; the golden store amortizes it, and the alternative is silent
mis-merges.

---

## 14. Pick the entity label, don't default to the shortest *(found by a test)*

**Failure.** Several spellings collapse to one normalized name and one has to
be the label. Choosing the shortest selected `CHEVRON U.S.A. INC.` over
`Chevron Products Company` — all-caps, suffix-laden, and the name a consultant
least expects to see.

**Decision.** Prefer the most frequent spelling, then non-shouted, then the
fewest stripped noise tokens, then shortest and lexical for stability.

**Cost.** Slightly more logic in a place that looks cosmetic. It is not
cosmetic: this string is what every downstream report shows.
