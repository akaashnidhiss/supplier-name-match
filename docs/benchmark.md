# Benchmark: blocking

Blocking decides which pairs of names a matcher compares. A true match that
blocking drops is lost: no model after it ever sees the pair. So this
benchmark measures blocking on its own, before any matching.

## Data

- 79,907 company names for 51,507 companies, from Wikidata (CC0). See [`bench/data/SOURCE.md`](../bench/data/SOURCE.md).
- Every company has an LEI (Legal Entity Identifier). Two names with the same LEI are the same legal entity.
- This gives 29,312 true pairs.
- 4,846 of them are **hard pairs**: the core names still differ after `parse_company_name` removes the legal form and country. An example is "IBM" against "International Business Machines Corporation".

## Results

Full data set, one thread, Intel laptop, 19 Dec 2026.

| Method | Recall, all pairs | Recall, hard pairs | Reduction | Candidate pairs | Seconds |
|---|---:|---:|---:|---:|---:|
| `first_word_raw` | 90.0% | 39.3% | 99.9840% | 511,775 | 2.5 |
| `first_word_core` | 90.0% | 39.3% | 99.9840% | 509,914 | 2.5 |
| `token_core` | 92.3% | 58.1% | 99.9708% | 933,157 | 2.8 |
| `qgram_topk` | 91.2% | 63.5% | 99.9798% | 646,432 | 81.8 |
| `minhash_lsh` | 93.6% | 61.2% | 99.8078% | 6,137,523 | 36.4 |
| `acronym` | 66.8% | 7.8% | 99.9839% | 513,553 | 4.2 |
| `combined` | 95.0% | 70.3% | 99.9421% | 1,847,691 | 81.2 |

- **Recall:** true pairs kept / all true pairs.
- **Reduction:** 1 − candidate pairs / all possible pairs (3.19 billion).
- **Seconds** includes parsing every name once (about 2 s).

## What the numbers say

1. **Blocking on the first word loses 61% of the hard pairs.** It is a common set-up, and its overall recall (90%) hides this, because most pairs are easy.
2. **Parsing alone does not fix first-word blocking.** The hard pairs differ in more than the legal form.
3. **The combined method keeps 70% of the hard pairs** for 3.6 times the candidates of first-word blocking. That is still 99.94% fewer pairs than comparing every pair.
4. **The pairs that every method misses are mostly translations and renames.** Examples are "Norwegian Red Cross" against "Norges Røde Kors" and "EDB ErgoGroup ASA" against "Evry ASA". Strings cannot find these; they need a registry or a model that knows the world.
5. **The acronym key is small on its own (7.8% of hard pairs)** but finds pairs that nothing else finds, such as "IBM".

## Methods

| Method | Key |
|---|---|
| `first_word_raw` | First word of the name as written |
| `first_word_core` | First word of the parsed core name |
| `token_core` | Any shared core word; words in more than 100 names are skipped |
| `qgram_topk` | For each name, the 10 names sharing the most rare 3-grams of the core |
| `minhash_lsh` | MinHash of core 3-grams, 16 bands of 2 rows |
| `acronym` | Initials of the name against a one-word core |
| `combined` | `qgram_topk` + `token_core` + `acronym` |

## Reproduce

```bash
pip install -e . certifi
python bench/fetch_wikidata.py     # or use the bundled CSV
python bench/blocking.py           # about 3 minutes
python bench/blocking.py --sample 3000   # about 4 seconds
```

Results are written to `bench/results/blocking.csv`.

## Limits

- The data is mostly Czech companies, and most pairs are easy. See the source notes.
- Recall is measured on name pairs inside this set. A real supplier master has typing errors and cut-off names that Wikidata does not have.
- No rival library is in this table yet. Splink, Dedupe and string_grouper come next.

# Benchmark: whole matchers

Every method gets the same test names and returns one group per company.

## Set-up

- **Test set:** 10,000 companies (15,491 names, 5,667 true pairs, 935 hard pairs).
- **Training set:** 3,000 other companies (4,621 names). No test company is in it.
- **Thresholds:** every method picks its match threshold on the training set, by pairwise F1.
- **Splink** is trained without labels (EM) on the training set. The saved model is then applied to the test set. It uses the parsed columns (core name with term-frequency adjustment, country, legal form) and blocks on first word or the first 4 letters.
- **Dedupe** gets the same parsed columns and 400 match and 400 non-match pairs from the training set. The non-matches are look-alike names, as active learning would show a person.
- **Ours** uses combined blocking, a gradient-boosted classifier on parser and string features, and then clustering.

## Results

| Method | Precision | Recall | F1 | Recall, hard pairs | B-cubed F1 | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| Ours, average-link clustering | 93.2% | 87.2% | **90.1%** | **25.4%** | **97.4%** | 16 |
| Ours, connected components | 84.2% | 86.6% | 85.4% | 21.6% | 96.9% | 14 |
| Splink | 77.0% | 85.5% | 81.0% | 12.0% | 95.9% | 5 |
| Dedupe | 64.5% | 84.5% | 73.2% | 23.1% | 95.0% | 94 |

## What the numbers say

1. **Clustering matters.** The same pair scores give 85.4% F1 with connected components and 90.1% with average link. Connected components chains A~B~C into one group; average link refuses a merge unless the groups agree on average.
2. **Splink is the fastest** and needs no labels. It loses most on hard pairs, because it blocks on the first word.
3. **Dedupe needs more labels than we gave it.** With 800 labelled pairs, its precision is 64.5%. More labels would likely help; its interactive labelling is built for that.
4. **No method finds more than a quarter of the hard pairs.** Strings cannot find translations and renames. Embeddings and an LLM step are next.

## Reproduce

```bash
pip install -e ".[bench]"
python bench/matching.py --methods ours_strings ours_strings_cc splink dedupe   # about 5 minutes
python bench/matching.py --test 1500 --train 800                                # about 1 minute
```

Rival set-up mistakes are easy to make. Our first runs gave Splink 3% recall and Dedupe 4% precision, both from our errors: a fixed threshold, and unbalanced labels. If you can make a rival score higher, open an issue.
