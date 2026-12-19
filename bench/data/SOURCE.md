# wikidata_lei_names.csv

- **Source:** Wikidata Query Service, https://query.wikidata.org/
- **Licence:** CC0 1.0 (Wikidata structured data). No attribution is required; we give it anyway.
- **Read on:** 19 Dec 2026, with `python bench/fetch_wikidata.py`.
- **What it holds:** every Wikidata item with an LEI (property P1278). For each item it gives the English label and every official name (property P1448).
- **Columns:** `lei`, `qid`, `country` (ISO 3166-1 alpha-2 of P17), `name`, `kind` (`label` or `official`), `lang`.
- **Size:** 80,381 names for 51,530 companies.
- **Labels:** two names with the same LEI are the same legal entity.

Known limits:
- **Czech companies are over-represented.** Bots imported them, so 22,273 of 34,761 official names are Czech.
- **Most pairs are easy.** They differ only in legal form or case. The benchmark reports hard pairs (core names still differ after parsing) as a separate column.
- **Some pairs are translations or renames** ("Norwegian Red Cross" against "Norges Røde Kors"). No string method can find these.
- **The data is a snapshot.** A later download gives different rows.
