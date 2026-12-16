# 15-year citation prediction — development log (2026-12-13)

Owner instruction (00:2x JST): ignore previous constraints, focus only on accuracy, 12 hours.

## Task & data
- Target: citations accumulated by publication_year+15 (exact: cited_by_count − counts_by_year after year+15). Model on log1p.
- Data: OpenAlex random samples of math+CS works with abstracts. 2008–2011: 96,253 papers (10 seeds × 10k sample);
  2003–2007: 7,946 (partial; OpenAlex free daily budget hit → 429).
- Split: time split. Main: train 2008–2010 / test 2011 (25,590). Repro: train 2008–2009 / test 2010 (25,137).
  Early stopping on the last training year only (test year never used for selection).
- Features use only information available at publication time; nothing about the paper's own citations.

## Cost
| when (JST) | service | calls | cost |
|---|---|---|---|
| 12-13 00:25 | OpenAlex sample 2008–2011 | ~500 | $0.05 (free tier) |
| 12-13 01:00 | OpenAlex sample 2003–2007 | ~45 | ~$0.02, then 429 (free budget exhausted; resets 09:00 JST) |
| — | LLM API | 0 | $0 |
| — | HuggingFace model download (SPECTER2) | — | free |

## Experiments
| # | features / change | test | Spearman | R²(log) | MAE(log) | top10% | decision |
|---|---|---|---|---|---|---|---|
| 1 | median baseline | 2011 | — | −0.17 | 1.114 | .066 | reference |
| 2 | meta + target enc. (venue, publisher, topic, inst, country, authors) + TF-IDF ridge + SVD → LightGBM | 2011 | **.7251** | .538 | .700 | .539 | baseline v1 |
| 3 | same | 2010 | .7252 | .537 | .705 | .536 | reproduces |
| 4 | + joint linear (TF-IDF + hashed one-hot cats) OOF | 2010 | .7254 | .537 | .706 | .536 | reject (no gain) |
| 5 | + 7,946 papers from 2003–2007 | 2010 | .7248 | .538 | .705 | .538 | reject (no gain) |

| 6 | LightGBM grid (leaves 15/63/255, …), chosen by val loss | 2010 | .7252 (63 best on val) | | | | keep defaults |
| 7 | + meta2 (core journal, DOAJ, ISSN, license, DOI, pdf, version, affil. fraction, company, topic score) | 2010 | .7264 | .539 | .703 | .535 | adopt (small) |
| 8 | + TF-IDF kNN label mean (20 nearest training papers, OOF) | 2010 | .7299 | .545 | .699 | .543 | adopt |

Top features (gain): venue target-encoding ≫ reference count > TF-IDF ridge > publisher > language > type > institutions/authors.
| 9 | best set (meta,meta2,te,tfidf,tknn) | 2011 | **.7283** | .541 | .698 | .539 | confirmed on main split |
| 10 | reusable pipeline `src/c15_pipeline.py` (fit/predict + 10%/90% quantile models) | 2011 | .7281 | .541 | .696 | — | 80% interval coverage 79.5% (calibrated) |
| 11 | learning curve: 50% of training data | 2011 | .7184 (vs ~.726 full, no tknn) | .525 | .710 | .519 | more data helps → fetch more after 09:00 JST |
| 12 | + SPECTER2 (specter2_base + proximity adapter, 128 tok) → OOF ridge, PCA-32, kNN label mean | 2010 | **.7353** | .555 | .693 | .548 | adopt (+.005 Spearman, +.010 R²) |

## Resumed 2026-12-13 10:35 JST (owner: expand data, keep trying, free tier only)
| when (JST) | service | calls | cost |
|---|---|---|---|
| 12-13 10:37– | OpenAlex sample seeds 11–15 (2008–2011 math/CS) | 250 | $0.025 (free tier) |
| 12-13 10:40– | OpenAlex citing papers of corpus nodes (placement expansion, page 1) | 228 | ~$0.023 (free tier) |
| 13 | same best set + spec (confirm) | 2011 | **.7348** | .553 | .689 | .547 | confirmed (+.0065 vs #9) |
| 14 | + 45k more 2008–2011 papers (seeds 11–15) with SPECTER2 | 2011 (test now 37,598 papers incl. new ones) | **.7397** | .568 | .675 | .562 | adopt (more data keeps helping) |
| 15 | **preprint scenario** (no venue, publisher, OA, licence/DOI/location, type) — best set + spec + more data | 2011 (37,598) | **.6986** | .485 | .741 | .484 | honest number for new arXiv preprints (−.041 vs published-paper setting) |

Note: the first preprint run (.7142) still leaked the work *type* (article/proceedings…); fixed by blanking type in the scenario. The .6986 above is the leak-free value.
| 16 | production pipeline `src/c15_pipeline.py` + SPECTER2, all data, saved `models/c15_spec_train2008-2010.pkl` | 2011 (37,598) | **.7387** | .566 | .679 | — | 80% interval coverage 80.0% (calibrated) |
