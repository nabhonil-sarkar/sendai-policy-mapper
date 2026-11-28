# Method

## Question

For each ASEAN national disaster risk reduction (DRR) plan, which Sendai Framework
targets and national/local actions does the plan give the least textual attention to?

This is a **screening** question about what plans *say*. It is not a question about
what governments implement, fund or achieve. The Sendai Framework Monitor is the
right source for those questions.

## Corpus

| Country | Document | Language | Pages | Passages |
|---|---|---|---|---|
| Philippines | NDRRMP 2020–2030 | en | 136 | 715 |
| Indonesia | RIPB 2020–2044 (Perpres 87/2020) | id | 31 | 78 |
| Indonesia | Renas PB 2020–2024 | id | 173 | 530 |
| Thailand | National Disaster Prevention and Mitigation Plan 2021–2027 | th | 259 | 1,312 |
| Viet Nam | Natural Disaster Management Plan by 2025 (Decision 342/QD-TTg), English translation | en | 24 | 128 |
| Malaysia | National DRR Policy 2030 | en | 53 | 114 |
| Myanmar | MAPDRR 2017 | en | 100 | 418 |
| Lao PDR | NSDRR 2021–2030 (Lao/English) | lo+en | 152 | 688 |
| ASEAN | AADMER Work Programme 2021–2025 | en | 134 | 775 |

No public standalone national plan could be retrieved for Brunei Darussalam, Cambodia
(its NAP-DRR 2019–2023 is not online; the older SNAP could not be downloaded) or Singapore.

Framework items: the 7 global targets (para. 18) and the 59 national and local actions
under the four priorities (paras 24, 27, 30, 33), parsed from the UNDRR PDF. Global and regional actions are
parsed but not scored. Each item has a short label written by hand (`framework.SHORT`).

## Pipeline

1. **Extraction.** PyMuPDF text, with hyphenation and line wraps repaired, page numbers
   dropped and Thai font-encoding debris (U+011E/U+011C) removed. Passages target 60
   word-equivalents (6 characters = 1 word for unspaced scripts) and never cross pages.
2. **Embedding.** `multilingual-e5-small` (ONNX, int8 quantised), with E5 `query:` and
   `passage:` prefixes. Query text = hand label + full item text. Plans in Thai and Indonesian are scored
   with Thai and Indonesian versions of the items and controls (`src/sendai_mapper/queries/`). These are
   condensed translations written with an LLM, and a native speaker should review them.
3. **Specificity.** The raw cosine similarity is centred per passage:
   `s(p,i) = cos(p,q_i) − mean_j cos(p,q_j)`. Without this step, generic paragraphs such as
   "DRR is a systematic approach…" were the top match for unrelated items like
   tourism and chronic disease (see the spot checks below).
4. **Evidence score.** `score(D,i)` = mean of the top 3 centred similarities in plan D.
   `z(D,i)` standardises this against the same statistic for 18–28 off-topic control
   queries (tax, trade, sport, broadband) written in the plan's query language.
5. **Relative attention.** The 66 z-scores of a plan are ranked and split into thirds
   (low / medium / high). The dashboard runs the pipeline twice, with e5-small and with
   `bge-m3` (int8 ONNX, CLS pooling), averages the two within-plan percentiles and splits the
   mean into thirds. A cell is flagged (faded) when the two models, taken separately, put
   the item in different thirds. Evidence passages and z-scores shown are e5-small's. This is the dashboard's default lens because it is
   comparable across languages and document lengths. Absolute evidence levels were not:
   with English queries, Indonesian and Thai plans scored systematically lower.
   With native-language queries, Thai scored systematically higher.

## Checks

* **Keyword-anchored retrieval** (`scripts/keyword_check.py`). For 18 items with an
  unambiguous English keyword (insurance, tourism, heritage, psychosocial …), in the
  5 English plans: share of (plan, item) pairs where a top-3 passage contains the
  keyword. Raw full-text queries: 0.34. Centred: 0.50. Centred with label and text (used): 0.61.
  The base rate of keyword passages is 1–3%. Caveat: the hand labels use some of the
  same keywords, so this check flatters label-based queries.
* **Graded retrieval benchmark** (`scripts/benchmark.py`, `bench/`). 32 (plan, item)
  pairs: 24 in six English documents, 4 in the Indonesian Renas PB and 4 in the Thai plan.
  The top 3 passages of every system were pooled and each graded 0 (not about the item),
  1 (relevant) or 2 (specific action or commitment). Grades are in `bench/labels.csv`.
  **They were assigned by an LLM (Claude) and still need review by the author.**

  | System | P@1 | P@3 | nDCG@3 | P@1 English (24) | P@1 Thai+Indonesian (8) |
  |---|---|---|---|---|---|
  | e5-small (default) | 0.75 | 0.57 | 0.62 | 0.71 | 0.88 |
  | bge-m3 | 0.69 | 0.57 | 0.59 | 0.67 | 0.75 |
  | bge-m3 + bge-reranker-v2-m3 (top 20) | 0.56 | 0.55 | 0.55 | 0.50 | 0.75 |
  | e5-small + bge-m3, reciprocal rank fusion | 0.69 | 0.60 | 0.65 | 0.62 | — |

  The larger model did not beat e5-small, and the cross-encoder reranker made the results
  worse. With 32 pairs none of these differences is
  significant. The two models' within-plan rankings correlate at Spearman 0.54–0.79 and
  agree on the third in 50–64% of items, so a single model's "low" is fragile. That is the
  reason for the two-model ensemble and the disagreement flag.
* **Commitment tagging (negative result).** `src/sendai_mapper/commitment.py` tags
  passages with cue phrases (budgets, agencies, deadlines, indicators) in English, Indonesian and Thai.
  On the benchmark, 3 of 18 grade-2 passages carried two or more cue types, against 4 of 21
  grade-1 passages. The tagging does not separate commitment from description and is not used.
* **Spot checks.** Before centring, the Malaysian policy's generic definition
  paragraph (p. 18) was the best match for tourism, mortality registry and insurance.
  After centring it was not.
* **Manual validation (to do).** `data/validation_sample.csv` holds 48 stratified
  (plan, item) pairs with the top passage. Label each one as 0 (not about the item), 1 (mentions it)
  or 2 (commits to action), then report agreement with the model levels.

## Known limits

* Similarity is not commitment. A plan that describes a problem scores the same as a
  plan that funds a programme for it.
* Outcome targets (T-a to T-d) match background sections on past losses and rank high almost everywhere.
* Larger embedding models and a reranker were tried (see the benchmark) and did not help.
  The bottleneck is the task: similarity finds passages about a topic, not commitments to it.
  Human-graded labels are the next step, before any further model work.
* The relative lens always marks a third of items "low", even in strong plans.
* Myanmar's plan predates its 2021 political crisis. Indonesia's Renas PB period has ended.
