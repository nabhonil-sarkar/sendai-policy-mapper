# Method

## Question

For each ASEAN national disaster risk reduction (DRR) plan and each Sendai Framework
target or national/local action: **which passages did the search find for this item, and
what kind of evidence are they?** Items are also ranked within each plan by how strongly
the search matched. A low rank means the search found less. It is not evidence that a
plan neglects an item; that claim would need manual reading of the whole plan.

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
   word-equivalents (6 characters = 1 word for unspaced scripts). About 10% of passages
   run onto the next page; each passage records its first and last PDF page
   (`page`, `page_end`, 1-based PDF page indexes) and, where it can be read, the number
   printed on those pages (`page_label`, `page_end_label`). Printed numbers come from the
   PDF's own page labels (Myanmar) or from a standalone number at the top or bottom of
   the page that agrees with a neighbouring page. They differ from the PDF index by 14 pages in the
   Philippine plan, 11 in the Thai plan and 18 in the Myanmar plan. Malaysia, Vietnam and the Indonesian
   RIPB have no printed numbers that could be read, so only PDF pages are given.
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
* **Evidence-type labels (v2, current)** (`scripts/regrade.py`, `bench/regraded_v2.csv`).
  The earlier 0–2 grades were replaced with labels that say what the text contains:
  `unrelated`, `background_or_mention`, `stated_objective`, `specified_action`,
  `insufficient_context`. The grader (Claude, `claude-opus-5-5`) sees the full Sendai item and the full
  passage, and nothing else: no retrieval score, rank, earlier grade or system name. Every
  positive label must quote the passage, and the quote is checked automatically as a
  substring after whitespace is collapsed. That catches invented quotes, not misreadings.
  No second model family was available, so each judgement was graded **twice, blind, in a
  different random order**, by separate sessions of the same model. This is a consistency
  check, not independent agreement. Where the two runs differ the label is `uncertain`.
  `human_label` columns are left blank for later review.
  * All 222 earlier judgements regraded: the runs agreed on 197 (89%), 25 are uncertain,
    and every positive label's quote was verified.
  * 12 test cases with clear expected answers were mixed in blind. Both runs matched all 12.
    C01/C02 were specified by the author: Malaysian passage 2816 sets a target to reduce the
    number of affected people, which must count for T-b and not for the mortality target T-a.
    C03–C12 were written by Claude, so they test the grader against the same model's own
    judgement and are weaker evidence.
  * Under the stricter, item-specific labels, the retrieval results look worse than under
    the old grades. Topical relevance and specified-action retrieval are reported
    separately (first result, 32 pairs):

  | System | Relevant by both runs | Same positive label in both runs | Specified action in both runs |
  |---|---|---|---|
  | e5-small | 16 / 32 | 14 / 32 | 7 / 32 |
  | bge-m3 | 17 / 32 | 15 / 32 | 6 / 32 |
  | bge-m3 + reranker | 16 / 32 | 12 / 32 | 5 / 32 |
  | e5-small + bge-m3 (RRF) | 19 / 32 | 15 / 32 | 9 / 32 |

  Disagreement is kept in two kinds: the runs disagree about *whether* a passage is relevant,
  or both call it relevant and differ on the *type* (for example objective versus action).
  The original labels are unchanged; these measures are derived from them.

  The old 0–2 grades had counted e5's first result as relevant in 24 of 32 pairs; 11 of 32
  had the old action-or-commitment grade. Much of that difference is passages about a
  neighbouring item (affected people for mortality, generic preparedness for stockpiles),
  which the new labels reject.
* **Second search for low-ranked items** (`scripts/second_search.py`, `bench/second_search.csv`).
  The relative ranking puts 22 of every plan's 66 items in the bottom third by construction,
  so each of these 176 country–item cells (198 plan–item pairs, as Indonesia has two plans)
  got a second search: the top 3 passages of the two embedding models (RRF), plus the top 3
  of a keyword search in the plan's language (`src/sendai_mapper/keywords/keywords.json`,
  written with an LLM; Indonesian and Thai lists need a native speaker's review; the Lao plan is searched with
  English keywords only). All 921 candidates were graded with the v2 labels in two blind runs (100
  disagreements, uncertain). Keyword candidates were far more often relevant than embedding
  candidates: 169 of 327 versus 116 of 550. Per cell, the best agreed label was a specified
  action in 56, a stated objective in 24 and background only in 46. In 50 cells,
  14 of them with only uncertain candidates, no supporting passage was found in the searches run. The dashboard
  shows the best supporting passage with its page, label and quote, or says "No supporting
  passage found in the searches run." A passage both runs judged relevant is shown even when
  they chose different positive labels ("Both runs found relevant evidence. They differed on
  stated objective versus specified action."). This corrected three cells that had wrongly said
  no support was found (Thailand P2-27j, Myanmar P1-24f, Philippines P3-30q), leaving 47. In
  29 of those 47 the keyword search returned no match at all; the dashboard says so and lists
  the keyword languages searched (the bilingual Lao plan: English only).
* **Held-out rank-band test** (`scripts/heldout.py`, `bench/heldout/`). Does a lower
  within-plan rank predict a lower chance of finding a documented objective or action?
  Keywords, grading instructions and candidate limit were frozen (hashes in
  `bench/heldout/freeze.json`, committed before grading). 6 plan–item pairs per band per plan
  (9 plans, 162 pairs) were drawn at random, excluding benchmark and calibration pairs.
  Every low-band pair had already been through the second search with the same frozen
  procedure, so the low band reuses those two runs; the 537 new medium- and high-band
  candidates were graded the same way (two blind runs, all quotes verified). Primary measure:
  the share of pairs where both runs label at least one candidate as a stated objective or
  specified action.

  | Band | All plans | National plans | ASEAN AADMER |
  |---|---|---|---|
  | Low | 24 / 54 (44%, 95% CI 32–58%) | 24 / 48 | 0 / 6 |
  | Medium | 37 / 54 (69%, 55–79%) | 32 / 48 | 5 / 6 |
  | High | 48 / 54 (89%, 78–95%) | 43 / 48 | 5 / 6 |

  High minus low is 44 points (plan-cluster bootstrap 95% interval 22–65). The share rises
  clearly with rank, so the rank is kept as a navigation aid and the difference is shown on the
  dashboard. It is not a verdict: almost half of low-ranked items still have a documented
  objective or action. Caveat: the low band's grades come from an earlier grading session than
  the medium and high bands', with the same frozen instructions and model.
* **Graded retrieval benchmark, v1 (superseded)** (`scripts/benchmark.py`, `bench/labels.csv`). 32 (plan, item)
  pairs: 24 in six English documents, 4 in the Indonesian Renas PB and 4 in the Thai plan.
  The top 3 passages of every system were pooled and each graded 0 (not about the item),
  1 (relevant) or 2 (specific action or commitment). Grades are in `bench/labels.csv`.
  **They were assigned by an LLM (Claude) without blinding and are kept only for the record.**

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
* **Human review (optional).** All evaluation is machine-graded. `bench/regraded_v2.csv`
  and `bench/second_search.csv` carry blank `human_label` / `human_notes` columns for
  later review; `data/validation_sample.csv` is the older 48-pair sample.

## Known limits

* Similarity is not commitment. A plan that describes a problem scores the same as a
  plan that funds a programme for it.
* Outcome targets (T-a to T-d) match background sections on past losses and rank high almost everywhere.
* Larger embedding models and a reranker were tried (see the benchmark) and did not help.
  The bottleneck is the task: similarity finds passages about a topic, not commitments to it.
  Human-graded labels are the next step, before any further model work.
* The relative lens always marks a third of items "low", even in strong plans.
* Myanmar's plan predates its 2021 political crisis. Indonesia's Renas PB period has ended.
