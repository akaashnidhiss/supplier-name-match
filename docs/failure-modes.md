# Failure modes

What goes wrong in entity resolution at scale, what it looks like from the
outside, and what this design does about it. The last section is the honest
part: what it does *not* protect against.

Each entry names the guard in code so a claim here can be checked against a
test.

---

## 1. Descriptor words dominate the vector

**Symptom.** Unrelated vendors cluster together. `Schneider Energy` and
`Chevron Energy` land in one group, and the output confidently merges two
companies that share nothing but a sector.

**Why.** Raw supplier names are mostly boilerplate. Legal forms, sector words
and geography are the longest signal two arbitrary names share, so they
dominate cosine distance.

**Guard.** Noise vocabulary is stripped before the vector is computed
(`normalize.py`). Cluster on what is left.

**Test.** `test_strips_legal_forms_punctuation_and_case`, and the demo, where
`Schneider Electric` and `Schneider Energy` stay separate.

---

## 2. Aggressive stripping erases the entity

**Symptom.** A bucket of unrelated companies share one entity. Everything
named after a sector — `Global Solutions Ltd`, `International Services Inc` —
collapses to the same empty key.

**Guard.** Noise removal never returns an empty name: if every token is noise,
the original tokens are kept. `protected_tokens` additionally exempts words
that are an identity rather than a descriptor, for lists containing companies
like `Energy Transfer`.

**Test.** `test_all_noise_name_keeps_its_tokens`,
`test_protected_tokens_survive_the_noise_list`.

---

## 3. A lossy key is used as an identity key

**Symptom.** The worst failure in this catalogue, because it is silent and sits
on the fastest path. An exact lookup returns the wrong company at confidence
1.0, and nothing in the output indicates why.

**Why.** `Acme Energy Inc` and `Acme Solutions Ltd` both normalize to `acme`.
Normalization is lossy on purpose. Key identity on it and different companies
become the same dictionary entry.

**Guard.** `recorded_names` are the raw inputs, matched case-insensitively.
Vectors stay keyed on the normalized form. The two are separate fields on the
record for exactly this reason.

**Test.** `test_exact_recall_does_not_fire_across_that_collision`,
`test_digit_bearing_names_keep_their_digits`.

---

## 4. Punctuated legal forms never match

**Symptom.** `A.B.B. Group Holdings` and `ABB Ltd` never merge, no matter how
good the model is, because they never reach the same cluster. Common enough in
European supplier masters to matter.

**Why.** Stripping punctuation turns `A.B.B.` into three single-character
tokens, matching neither the undotted spelling nor the noise vocabulary.

**Guard.** Runs of single characters are rejoined after punctuation is
stripped.

**Test.** `test_punctuated_initialisms_rejoin`,
`test_dotted_legal_forms_match_their_undotted_spelling`. Found by a failing
test, not by inspection.

---

## 5. The model invents a canonical name

**Symptom.** The output contains a well-formed entity name that appears in no
source system. Downstream joins fail against every table, and nobody can trace
where the name came from.

**Guard.** The canonical must be one of the input names, enforced by a Pydantic
`model_validator` that receives the sent names as validation context, rather
than merely requested in the prompt. Hallucination becomes a mechanical
validation error.

A provider's structured-output mode does not cover this. It enforces the
schema, which is shape only; whether a value was *selected from the input* or
invented depends on the request, and no static schema can say.

**Test.** `test_canonical_must_come_from_the_input`.

---

## 6. Malformed structured output, retried at full price

**Symptom.** Cost climbs and throughput drops while the same cluster fails
repeatedly. Re-issuing an identical prompt mostly reproduces the identical bad
response.

**Guard.** One repair pass carrying Pydantic's error list and the malformed
payload — field path and reason per error, e.g.
`assignments.0.confidence: Input should be a valid number`. Naming the
violation fixes far more reliably than re-asking. A second failure abstains the
cluster.

**Test.** `test_repair_pass_feeds_the_exact_validator_error_back`,
`test_two_failures_abstain_rather_than_guess`.

---

## 7. A shaky merge enters memory and compounds

**Symptom.** One bad decision appears in every later run. Because it now
arrives via recall, it is reported at high confidence and never revisited.

**Guard.** Only decisions at or above `promotion_threshold` are promoted.
Below it, the run still answers, but the answer stays out of the store and the
row goes to review.

**Test.** covered by the promotion path in `test_loop.py`.

---

## 8. Two records for one company

**Symptom.** The failure the loop cannot detect after the fact. `PWC` and
`PricewaterhouseCoopers` both exist as entities, each accumulating names, each
giving a different answer for the same supplier. No downstream consumer can
tell which is right, and no later run will notice.

**Why.** A reviewer validating a name cannot see the whole store.

**Guard.** Every proposed entity name is checked against existing entities
before admission. A match above `collision_threshold` is refused and returned
with the record it appears to duplicate.

**Test.** `test_a_near_duplicate_entity_is_refused_and_queued`,
`test_the_guard_runs_before_resolution_not_after`.

---

## 9. Every run pays for names it has already seen

**Symptom.** Cost is proportional to rows submitted rather than to novelty.
The tenth run over an overlapping extract costs the same as the first.

**Guard.** The recall ladder, plus promoting *every* terminal decision —
including singletons, which are the majority of real supplier data. A name
that arrives by vector similarity is recorded so it becomes an exact hit next
time.

**Test.** `test_second_run_spends_no_inference`,
`test_exact_recall_needs_no_embedding`. Found by a failing test: singletons
were originally resolved but never remembered, so every run re-embedded the
entire corpus.

---

## 10. Changed rules, inherited answers

**Symptom.** The noise vocabulary or merge depth is updated and results only
partly reflect it, because recall keeps returning decisions made under the old
rules. Impossible to explain to a client.

**Guard.** Records are scoped by `definition@version`. A version bump does not
inherit.

**Test.** `test_definition_version_bump_starts_a_fresh_scope`.

---

## 11. Manual review evaporates

**Symptom.** Consultants correct the same names on every project. Effort spent
in a spreadsheet dies with the engagement.

**Guard.** Answered review rows are loaded as truth before each run, stored at
confidence 1.0, and marked human-verified so no later model output can move
them. Reassigning a name detaches it from the record that wrongly claimed it.

**Test.** `test_an_answered_review_row_becomes_truth_on_the_next_run`,
`test_a_human_answer_is_not_overwritten_by_the_model`.

---

## 12. High accuracy, wrong numbers

**Symptom.** Evaluation reports 96% and the client's category baseline is
visibly wrong. Thousands of small line items are right; one large contract is
not.

**Guard.** Every mention carries a business weight and the CI gate runs on
weighted accuracy, reporting the largest miss by weight. The gap between plain
and weighted accuracy is the signal that errors are concentrated where they
cost most.

**Test.** `test_one_large_error_sinks_weighted_accuracy_while_plain_accuracy_holds`,
`test_gate_fails_on_weighted_accuracy_not_plain_accuracy`.

---

## What this does not protect against

Stated plainly, because a catalogue that only lists wins is not useful.

- **Semantic duplicates the embedder cannot see.** With a lexical embedder,
  `PWC` and `PricewaterhouseCoopers` share almost no character n-grams, so the
  collision guard in §8 does not fire. A semantic embedding model closes this;
  the guard logic is unchanged. Pinned as
  `test_lexically_distant_duplicates_need_a_semantic_embedder` so the limit is
  documented rather than discovered.
- **A confident, wrong reviewer.** Human answers are trusted permanently by
  design. Only another reviewer can undo one.
- **Single-linkage chaining.** Clustering can connect two distinct entities
  through a bridging name. The judge is positioned to split them, but a judge
  that agrees with the chain will not.
- **Concurrent writers to the golden store.** The reference implementation
  writes atomically but does not lock. Two workers promoting simultaneously can
  lose one update. A deployment needs the store's own transactions.
- **A wrong definition.** If the noise vocabulary strips something identifying
  and `protected_tokens` does not cover it, everything downstream is confidently
  wrong. Nothing in the runtime can detect this; only evaluation against
  labelled truth will.
