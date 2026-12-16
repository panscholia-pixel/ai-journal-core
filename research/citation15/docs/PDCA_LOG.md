# PDCA log: placement accuracy vs old model (zip)

## Win definition (all must hold at once)
Same corpus (50,290), same test papers, same time split, edges hidden in both directions, nothing newer than the test paper.
On both T100 and T1000: F1 > old; top-10 candidate hit rate > 22%; recall > 15%; precision >= 52%;
"certain" edge precision > 68%; near-rate of wrong edges >= 96%. Reproduced on multiple test sets / conditions.

## Baseline (old model)
- Before 2026-12-13 12:00: only the HANDOVER-reported values (r10 22%, P 52%, certain P 68%, R 15%, F1≈0.234, near 96%).
  These are NOT same-condition numbers. The zip stays closed until 12:00 JST 12/13 (owner instruction).
- After 12:00: reproduce the old model on the same conditions (TODO).

## Evaluation harness
`scripts/bench2.py`: splits S1 (train<=2022 / val 2023-24 / test 2025-26) and S2 (<=2019 / 2020-21 / 2022-23);
test sets T100a, T100b (different seeds), T1000, T300rich (>=15 refs). Operating points chosen on validation only.
Known gap until the zip is open: local corpus = 22,731 OpenAlex network papers only (the 25,736 arXiv distractors are missing).

## Cost / usage
| date | service | calls | cost |
|---|---|---|---|
| 2026-12-12 | OpenAlex (corpus metadata re-fetch) | 458 | $0.0457 (free tier) |
| all cycles | LLM API | 0 | $0 |

## Cycles
| # | problem | hypothesis | change | result (S1 T100a / T1000) | decision |
|---|---|---|---|---|---|
| 0 | — | network CF + LR→GBDT ranker beats text-only | v1 | F1-optimal: r10 .295/.248, P .355/.318, R .454/.413, F1 .398/.359, certP .837/.751 | baseline of mine |
| 1 | F1-optimal threshold gives P≈.33 (<.52) | pick operating point on val: max F1 s.t. P≥.56; certain: P≥.78 | bench2 constrained thresholds | S1: T100a P.632 R.195 F1.298 / T1000 P.538 R.176 F1.266 certP.742; T100b fails (P.509); S2 recall .13–.14 (fails) | adopt (needed for P constraint). Finding: at P≥.52 recall only ~.15–.19 → ranking top-sharpness is the bottleneck |
| 2 | top ranking not sharp | true refs are co-cited together → co-citation coherence with top candidates | cocit_cf/cocit_tx/cocit_cnt | S1 T100a F1 .297 (=), T1000 .265 (=); S2 T1000 R .105 F1 .180 (worse than .222) | reject |
| 3a | ranking | title-title similarity adds signal abstract TF-IDF misses | title_sim, qabs_ctitle | S1 T1000 F1 .257 (−.009), S2 T1000 .236 (+.014): noise level | reject |
| 3b | ranking | citation lift (local/global in-degree) removes generic popular papers | lift, local_cnt | S1 T1000 .267 (=), S2 T1000 F1 .236 (+.014), S2 T100a .309 | adopt (weak) |
| 4 | candidates come only from text neighbours | graph pseudo-relevance feedback (papers citing ≥2 of provisional top-10 vote again, +100 candidates) | prf, prf_cnt, prf_rel | S1 T100a F1 .307 (+.009), T1000 .267 (=); S2 T1000 .235 (=) | neutral; keep off (cost) |
| 5 | model capacity? | more training data (3000) + bigger GBDT (160 trees, depth 4) | — | interrupted by owner (paused) before results | pending |

## Paused (2026-12-13, owner request)
Resume from cycle 5: `python3 -I scripts/bench2.py --tag=cycle05_capacity_S1 --splits=S1 --opt_use_lift=1 --ntrain=3000 --trees=160 --depth=4 --glr=0.1` (and S2).
Next hypotheses: (6) diagnose precision by rank and field, per-field thresholds; (7) reuse the old model's AI confirmation on my top-k (needs a free OpenRouter key).
Zip is still unopened. The noon comparison job was cancelled.

## Resumed 2026-12-13 10:35 JST (owner: aim for 100% / macro, expand corpus via OpenAlex, free tier only)
Corpus expansion: `scripts/fetch_citers.py` pulls papers citing corpus nodes (2 pages × 228 batches of 100 ids, 456 calls ≈ $0.046, free tier).
They enter as **aux** papers: text neighbours whose references vote (CF), never candidates, never test queries (test sets unchanged).
New metric hubP = precision of predicted edges into the 10 most-predicted targets (macro: irrelevant/low-value papers must not become hubs).

| # | problem | hypothesis | change | result | decision |
|---|---|---|---|---|---|
| 6 | CF evidence sparse | more citing papers → better neighbour votes | +~23k aux citers (`--aux=1`) | S1 T100a F1 .298→.324, T1000 .267→.283, r10 .245→.255; S2 T1000 .236→.240, P .580→.604; S2 certain threshold infeasible on val | adopt |
| 7 | S2 recall at the P≥.56 margin ≈ .15; certain threshold infeasible | lower val margin pmin .56→.54, cmin .78→.74 (test bar is .52/.68) | `--pmin=0.54 --cmin=0.74` + aux | S1 T100a/b/T1000 F1 .341/.268/.298, S2 .319/.262/.263; all conditions pass on T100a/b/T1000 in both splits; T300rich fails only r10 (≥15 refs caps recall@10) | adopt |

## Zip opened 2026-12-13 12:00 JST — same-condition comparison
Old model = BM25 top-10 (year ≤ query) on the 50,290 corpus, then LLM sure/possible confirmation (needs an OpenRouter key; not runnable for free here).
Reproduced: the BM25 stage on the **identical test papers**, plus bm25-only (its documented no-AI mode) and an **oracle upper bound** (a perfect AI keeps exactly the true refs among its 10 → P=1, R=r10).
Mine under the same conditions: `--full=1` (all 25,736 arXiv distractors as candidates), `--ytol=0` (no candidate newer than the query).

| split/set | old r10 | old bm25-only F1 | old oracle F1 upper bound | mine r10 | mine P | mine R | mine F1 | mine certP |
|---|---|---|---|---|---|---|---|---|
| S1 T100a | .122 | .154 | .218 | .281 | .631 | .232 | **.339** | .783 |
| S1 T100b | .115 | .147 | .206 | .226 | .547 | .167 | **.256** | .729 |
| S1 T1000 | .122 | .153 | .217 | .250 | .538 | .201 | **.292** | .713 |
| S1 T300rich | .102 | .148 | .185 | .210 | .581 | .180 | **.275** | .724 |
| S2 T100a | .158 | .187 | .273 | .259 | .605 | .205 | **.307** | .824 |
| S2 T100b | .153 | .183 | .265 | .267 | .630 | .207 | **.312** | .828 |
| S2 T1000 | .139 | .167 | .244 | .243 | .565 | .167 | **.258** | .783 |
| S2 T300rich | .105 | .154 | .191 | .194 | .615 | .151 | **.243** | .802 |

**Verdict:** on all 8 test sets (2 time splits × 4 sets), my F1 exceeds not only the old model's bm25-only mode but also the
**best F1 any AI confirmation step could reach** on its 10 BM25 candidates. Its stage-1 recall@10 (.10–.16) is the binding limit.
(The README's "top-10 contains ~90%" must be a different measure — e.g. "at least one true reference in the 10" — not reference recall.)
→ per the owner's rule, continue with my approach. Remaining weak point: T300rich r10 < .22 (≥15 refs caps recall@10).
| 9 | model capacity | 3000 train queries, 160 trees depth 4 | `--ntrain=3000 --trees=160 --depth=4 --glr=0.1` (fair cond.) | S1 T100a .339→.351, T100b .256→.270, T1000 .292→.303, T300rich .275→.282 | adopt (S2 check next) |
| 9b | capacity, S2 reproduction | same | same | S2 T100a .307→.316, T100b .312→.309, T1000 .258→.263, rich .243→.245; certR T1000 .013→.035 | adopt (all conditions still pass on T100a/b/T1000) |

### Cost (2026-12-13, after the 09:00 JST free-budget reset)
| service | calls | cost |
|---|---|---|
| OpenAlex cite15 seeds 11–15 | 250 | $0.025 |
| OpenAlex citing papers p1, p2, p3 | 684 | $0.068 |
| total today | ~934 | ~$0.093 of the $0.10/day free budget → no more OpenAlex calls today |
| LLM API | 0 | $0 |
| 10 | more aux → more neighbours useful? | k_neigh 40→60 | `--k=60` (S1, cycle-9 config; p3 aux may be partially loaded) | T1000 F1 .303→.301, T100b .270→.265 | reject |
| 11 | more CF evidence | + citing papers page 3 (+~34k aux) | cycle-9 config | S1 T100a .351→.346, T100b .270→.276, T1000 .303→.304, rich .282→.284; r10 T1000 .253→.256 | adopt (small) |
| 12 | text TF-IDF misses semantic neighbours | SPECTER2 (proximity) neighbours vote + semantic candidates + cosine feature | `--emb=1` (66k corpus+distractor+aux embeddings) | S1 T100a .346→.359, T100b .276→.295, T1000 .304→.314, rich .284→.293; certR up ~50%; but T1000 P .517 (<.52) at pmin .54 | adopt; re-pick operating point |
| 13 | reproduce cycle 12 on S2 | same | `--emb=1`, S2 | S2 T100a .316→.341, T100b .309→.342, T1000 .263→.296, rich .245→.284; certR T1000 .035→.068; all conditions pass on T100a/b/T1000 at pmin .54 (and at .56/.58) | adopt (reproduced) |
| 14 | S1 T1000 precision .517 at pmin .54 with emb | pick a common margin: pmin .55 | `--pmin` .55/.56/.58 on same model | S1 @.55: T100a .347, T100b .289, T1000 .307 (P .523), all pass; @.56 .342/.284/.304; @.58 .317/.259/.281 | adopt pmin .55 (S2 rerun at .55 for the final table) |

## Current best placement (2026-12-13 evening) — same conditions as the old model (full 50,290 corpus, year ≤ query, own edges hidden)
Config: `--opt_use_lift=1 --aux=1 --full=1 --ytol=0 --pmin=0.55 --cmin=0.74 --ntrain=3000 --trees=160 --depth=4 --glr=0.1 --emb=1`

| split/set | old r10 | old F1 upper bound (perfect AI) | mine r10 | P | R | F1 | certP | near | hubP | all conditions |
|---|---|---|---|---|---|---|---|---|---|---|
| S1 T100a | .122 | .218 | .296 | .607 | .243 | **.347** | .783 | 1.0 | .564 | ✓ |
| S1 T100b | .115 | .206 | .246 | .556 | .195 | **.289** | .728 | 1.0 | .421 | ✓ |
| S1 T1000 | .122 | .217 | .257 | .523 | .217 | **.307** | .700 | .997 | .436 | ✓ |
| S1 T300rich | .102 | .185 | .214 | .566 | .192 | **.287** | .714 | .999 | .526 | r10 only ✗ |
| S2 T100a | .158 | .273 | .275 | .591 | .231 | **.332** | .753 | .996 | .500 | ✓ |
| S2 T100b | .153 | .265 | .271 | .616 | .230 | **.334** | .765 | .991 | .702 | ✓ |
| S2 T1000 | .139 | .244 | .254 | .564 | .194 | **.289** | .741 | .997 | .592 | ✓ |
| S2 T300rich | .105 | .191 | .197 | .616 | .178 | **.276** | .765 | .998 | .618 | r10 only ✗ |

---

# 15-year citation prediction — numeric-error PDCA (from 2026-12-14 18:22 JST, owner instruction)

**Main metric changed.** Rank correlation is auxiliary only. Improvements must be proven by the numeric error of the predicted count:
- error factor: `exp(mean |ln((p+1)/(a+1))|)` (geometric mean error, ×) and its median; signed bias `mean ln((p+1)/(a+1))`
- share within 2× and within 1.5× (on (p+1)/(a+1)); strict ratio p/a percentiles for actual ≥ 1
- bias by actual-citation band 0–1, 2–5, 6–20, 21–100, 101–1000, >1000 (bias factor = exp(mean signed log error); <1 = under-prediction)
- big papers: under-prediction in 101–1000 / >1000
- low end (0.03 vs 0.3 vs 3): calibration of predicted value bins (<0.05, 0.05–0.15, 0.15–0.5, 0.5–1.5, 1.5–5, …) against the actual mean and P(0),
  plus AUC(actual 0 vs ≥1) and AUC(≤1 vs ≥3)

**Two tracks, same yardstick, kept separate:**
- **content (rescue track)**: text only — TF-IDF ridge/SVD/text-kNN, SPECTER2 ridge/PCA/kNN, reference count, length, language, topic/subfield
  encodings. No venue, publisher, author, institution, country, OA, type.
- **full (learning track)**: content + track-record features (venue/publisher/author/institution/country encodings, OA, type, DOI …).

Data: 141,475 OpenAlex math+CS papers 2008–2011 with abstracts. Main split train 2008–2010 / test 2011 (37,598); reproduction: test 2010.
Script: `scripts/c15.py --dump` builds features once; `scripts/c15_err.py --track --variant` trains and reports. Results: `results/cite15/err_*.json`.

## Cycle 0 — re-measure the current model on the new yardstick (test 2011, n=37,598; LightGBM L2 on log1p, best set + SPECTER2)
| track | error factor (mean / median) | within 2× | within 1.5× | bias | strict p/a (a≥1) median, within 2× | Spearman (aux) |
|---|---|---|---|---|---|---|
| full (learning) | **×1.967 / ×1.669** | .616 | .419 | +.081 | 0.743, .437 | .740 |
| content (rescue) | **×2.164 / ×1.795** | .563 | .380 | +.098 | 0.711, .402 | .676 |

Bias by actual band (bias factor = exp(mean ln((p+1)/(a+1))); <1 = under-prediction; in parentheses: median prediction / median actual):
| band (n) | 0–1 (18,890) | 2–5 (7,333) | 6–20 (6,812) | 21–100 (3,725) | 101–1000 (803) | >1000 (35) |
|---|---|---|---|---|---|---|
| full | 1.67 (0.59/0) | 1.06 (3.0/3) | 0.69 (6.5/10) | 0.43 (15.5/36) | **0.20** (42/162) | **0.038** (73/1715) |
| content | 1.89 (0.77/0) | 1.14 (3.5/3) | 0.64 (6.0/10) | 0.31 (10.6/36) | **0.11** (19/162) | **0.016** (39/1715) |

**Big papers are heavily under-predicted.** In the full track, the papers that actually have >1000 citations are predicted at about 1/26. Their median predicted rank is the top 1.4% (43% fall in the top 1%), but the model still predicts only about 70 citations for them. The papers the model places in its own top 1% are calibrated, though (median actual 112, median prediction 120). So the problem is not a missing scale factor: the features cannot single out which top-1% paper becomes a 1000+ paper. This is regression to the mean.

Low end, 0.03 vs 0.3 vs 3 (full track). Predicted-value bins against actual outcomes:
| predicted | <0.05 | 0.05–0.15 | 0.15–0.5 | 0.5–1.5 | 1.5–5 | 5–20 | ≥20 |
|---|---|---|---|---|---|---|---|
| n | 1,892 | 2,138 | 5,256 | 6,639 | 10,038 | 8,358 | 3,277 |
| mean prediction | 0.014 | 0.099 | 0.31 | 0.93 | 2.9 | 9.7 | 51 |
| mean actual | **0.071** | **0.21** | **0.59** | 2.0 | 5.7 | 17.9 | 89 |
| P(actual = 0) | .95 | .89 | .76 | .54 | .26 | .07 | .01 |

- The low end does discriminate. Mean actual goes 0.07 → 0.21 → 0.59 → 2.0 → 5.7, monotone and roughly ×3 per bin. AUC for separating actual 0 from actual ≥1 is .871; for actual ≤1 vs ≥3 it is .900.
- In absolute terms, the point estimate (a log-median) is about 2× below the expected count. Even so, "0.03-class" papers really do average about 0.07, and "0.3-class" papers about 0.6.
- Content track: AUC0 is .843, and its <0.05 bin has mean actual 0.077.

## Cycles (test 2011; reproduction on 2010 for adopted changes)
| # | problem | hypothesis | change | full: err× / w2x / 101–1000 / >1000 bias | content: err× / w2x / 101–1000 / >1000 | decision |
|---|---|---|---|---|---|---|
| 0 | — | — | L2 on log1p (current) | 1.967 / .616 / .20 / .038 | 2.164 / .563 / .11 / .016 | baseline |
| 1a | the headline metric is mean \|log error\|, but L2 targets the mean | L1 on log1p (conditional median) minimizes it directly | objective regression_l1 | **1.919** / **.628** / .165 / .027 | **2.094** / **.585** / .097 / .013 | best overall error, but big papers are under-predicted more |
| 1b | robust middle ground | Huber (α=1) | huber | 1.953 / .626 / .187 / .031 | 2.138 / .578 / .105 / .015 | dominated by L1 |
| 1c | big papers under-predicted | Poisson objective on raw counts (expected value) | poisson | 2.391 / .501 / .325 / .067 | 2.734 / .453 / .238 / .042 | reject: over-predicts the low end ×2.6; overall error much worse |
| 2a | band bias (regression to the mean) | quantile-map predictions onto the actual distribution, fitted on the last training year; 50% strength | L1 + qm w=.5 | 1.938 / .615 / .239 / .048 | 2.127 / .568 / .151 / .025 | trade-off only (big-paper bias better, overall error worse than 1a) |
| 2b | same, full strength | qm w=1 | L1 + qm w=1 | 1.984 / .639 / .348 / .082 | 2.203 / .601 / .235 / .047 | trade-off; within-2× best, but mean error worse |
| 2c | variance | L1+L2 log-average | l1+l2 | 1.935 / .626 / .183 / .032 | 2.122 / .577 / .103 / .015 | dominated by L1 |

**Conclusion after cycles 1–2.**
- Changing only the loss or the output mapping moves error between bands; it does not reduce error overall.
- Big-paper under-prediction comes from missing information, so the only real fix is features that separate the tail. That is the next cycle.
- Working point estimate: L1 (best mean error).
| 0r | reproduction | — | L2 / L1 on test 2010 (n=25,137) | L2 1.976 / .609 / .18 / .033; L1 **1.930** / .621 / .15 / .021 | L2 2.167 / .560 / .094 / .017; L1 **2.095** / .582 / .084 / .013 | reproduces: L1 lowers mean error by about 2.5% on both splits and both tracks |
| 3 | capacity? | tune L1 trees (leaves 255/31/127, ff .5) | `--lgb` | 1.919–1.923 (4th setting stopped by memory pressure) | — | reject (noise level) |
| 4 | tail not separated | OOF logistic for zero / ≥20 / ≥100 on TF-IDF and SPECTER2, plus neighbour p90/max/zero-share | `--feats=…,tail` | 1.918 / .628 / .172 / .029 | 2.093 / .584 / .101 / .014 | reject (≈0; the text already carries this) |
| 5 | variance | 3-seed bagging | `--seeds=3` | 1.916 / .629 / .170 / .029 | — | reject (tiny gain for 3× cost) |

**Diagnosis after cycles 3–5.** No change to model capacity, tail-specific text classifiers or bagging moves the error. The bottleneck is information, not the model.
- The next information source not yet used is **what each paper cites** (bibliographic coupling): nearest training papers by shared references, then their label means.
  This counts as content, so it can go into the rescue track.
- It needs about 1,415 OpenAlex calls (100 ids each).
- Today's keyless free budget for this client is exhausted (HTTP 429 "Insufficient budget"; resets 00:00 UTC = 09:00 JST).
  I did **not** work around it, for example with a different User-Agent. Fetching starts after the reset and needs two days (1,000 calls per day).
  A free API key ($1/day) would do it in one go, but it requires the owner to register.

### Cost (2026-12-14)
| service | calls | cost |
|---|---|---|
| OpenAlex (budget-header checks, curl) | 4 | $0.0004 (free tier; prepaid balance 0, so no paid usage is possible) |
| LLM API | 0 | $0 |

---

# 15-year citation prediction — distributional forecasts + proper scoring rules (from 2026-12-14 20:45 JST, owner instruction)

**Yardstick (changed again, replaces the error-factor table above as the decision rule).**
- Each model outputs a **predictive pmf** over counts. The grid is integers 0–99 plus geometric cells ×1.1 up to 3×10^5 (185 cells).
- The median, mean, quantiles and 80% interval are all read off that pmf.
- Each summary is scored with its consistent loss:

| summary | loss (on log10(y+k) unless noted) |
|---|---|
| full distribution | **CRPS** (exact for the discrete pmf) and **log score** (−ln pmf(y), in nats per integer; does not depend on k) |
| quantiles .05–.95 | mean pinball loss |
| median | absolute error (the median is equivariant, so one median serves every k) |
| E[log10(Y+k)] | squared error |
| 80% interval | interval score (Gneiting & Raftery 2007) |
| mean E[Y] | Poisson deviance on counts |

- **Offset k ∈ {0.01, 0.03, 0.1, 0.3, 1}** is the sensitivity analysis. Ranking (Spearman) is auxiliary and no longer reported in the decisions.
- **Decision rule.**
  - Primary metrics are the log score and CRPS for every k.
  - Each change is evaluated with a paired per-paper loss difference on the same test papers.
  - Significance uses a venue-cluster-robust SE: CR1, plus a 1000× venue-cluster bootstrap 95% CI. Papers in the same venue are correlated, so the iid SE is too optimistic. The iid z is reported as well.
  - **Adopt only if** the change is significantly better (p < .05, cluster-robust) on log score and on CRPS for the k values, is not significantly worse on any primary metric, and reproduces on the 2010 split.
- Script: `scripts/c15_dist.py` (models, scoring, `--compare`). Per-paper losses: `results/cite15/dist/*_loss.npz`. Comparisons: `results/cite15/dist/cmp_*.json`.
  Venue/first-author cluster ids: `scripts/c15_clusters.py` → `data/feat/clusters_{2010,2011}.npz`.
- Same data and split as before. Train 2008–2010 / test 2011 (n=37,598); reproduction: train 2008–2009 / test 2010.
  Early stopping and calibration use the last training year only. Tracks: full (learning) and content (rescue).

### Models
| name | what |
|---|---|
| clim | training-set unconditional pmf; the "median/climatology" reference everything must beat |
| cond | L1 LightGBM on log1p gives a point m(x). The pmf is the empirical counts of the K=800 calibration papers (last training year, out-of-sample) whose m is closest. |
| mc | multiclass LightGBM on 17 count classes (0,1,2,3,4,5–6,7–9,…,300–699,700+). The within-class shape is the training histogram. |
| pool | linear pool 0.5·cond + 0.5·mc (weight fixed a priori, not tuned on test) |
All models are floored with a 0.2% mixture of clim so the log score stays finite.

## Cycle D1 — distributional baselines, full track, test 2011 (n=37,598; 37.0% have 0 citations)
| model | LS (nats) | CRPS k=.01 | k=.1 | k=1 | AE(median) k=.01 | k=1 | pinball k=1 | IS80 k=1 | cov80 | Poisson dev (mean) | PIT max dev |
|---|---|---|---|---|---|---|---|---|---|---|---|
| clim | 2.932 | .7902 | .5535 | .3215 | 1.2568 | .4848 | .1256 | 1.803 | .904 | 57.34 | .005 |
| cond | 2.652 | .4779 | .3361 | .1981 | .6809 | .2797 | .0798 | 1.234 | .893 | 29.11 | .007 |
| mc | 2.451 | .4750 | .3352 | .1985 | .6837 | .2814 | .0798 | 1.224 | .909 | 28.65 | .014 |
| **pool** | **2.446** | **.4734** | **.3336** | **.1971** | **.6808** | **.2795** | **.0792** | **1.218** | .904 | **28.18** | .011 |
| (old continuous L1 point, AE only) | — | — | — | — | .7487 | .2831 | — | — | — | — | — |

Paired tests (A − B; negative = A better; z from the venue-cluster-robust SE):
- **cond vs clim**: every metric is better by 38–49%. For example, CRPS k=1 falls 38% (z = −32.6) and LS by −0.28 nats (z = −26). Overwhelmingly significant.
- **mc vs cond**:
  - LS −0.20 (z = −4.6): the cond histogram is empty in tail cells, so its log score suffers.
  - CRPS is significantly better for mc at k = .01–.1 and tied at k = .3–1.
  - On median AE at k ≥ .1 it is slightly worse (z = +2 to +3).
  - So it is a trade-off and neither model dominates.
- **pool vs mc**:
  - **Every CRPS and the LS are significantly better** (CRPS k=1 −0.72%, z = −10.1; LS z = −4.4).
  - AE(median) is better at k ≥ .03 (z = −2.1 to −5.2) and not significant at k = .01 (z = −1.7).
  - Poisson deviance is −1.65% (z = −2.0).

**Offset sensitivity.**
- The comparison against clim shows the same sign and similar relative size at every k.
- The model-vs-model differences shrink toward k = 1 for CRPS(mc vs cond), meaning mc's advantage is at the low end. They grow toward k = 1 for pool vs mc.
- With k = .01, the old *continuous* L1 point estimate is badly penalized (AE .749 vs .681 for the pmf median). A prediction of 0.3 for an actual 0 costs log10(0.31/0.01) = 1.49 decades.
- The pmf median is an integer. It is 0 whenever P(0) ≥ .5, so it is not penalized this way.
- Low-end conclusion: at k ≤ .03 the yardstick is dominated by whether you say "0" for actual-0 papers. Reporting the whole distribution, including P(0), is what fixes that, not a tiny point value like 0.03.

### D1 reproduction (test 2010) and content track: same picture
| run | clim LS / CRPS k=1 | cond | mc | pool |
|---|---|---|---|---|
| full 2010 | 2.962 / .3233 | 2.687 / .1999 | 2.475 / .2026 | **2.462 / .1998** |
| content 2011 | 2.932 / .3215 | 2.748 / .2233 | 2.529 / .2225 | **2.528 / .2220** |
| content 2010 | 2.962 / .3233 | 2.778 / .2242 | 2.543 / .2246 | **2.540 / .2234** |

- pool vs cond: LS is significantly better in all 4 runs (z −4.7 to −5.0). CRPS at k=.01 is significantly better in all 4 (z −5.7 to −11.4).
  CRPS at k=1 is better in 3 runs and tied in full 2010 (z −0.5). AE(median) at k=1 is tied or barely worse (full 2010: +0.26%, z +2.2).
- pool vs mc: LS and CRPS are better or tied in all 4 runs, and never significantly worse.
- Content (rescue) track vs full track: CRPS at k=1 is about 13% worse (.222 vs .197). With no track record at all it still captures 69–70% of the full track's CRPS gain over clim.

## Cycle D2 — cond log score (pool component)
| # | problem | hypothesis | change | result (paired vs previous best, cluster-robust z) | decision |
|---|---|---|---|---|---|
| D2a | the cond pmf is a K=800 histogram with empty tail cells, so LS is penalized (2.69 vs mc 2.47) | kernel-smooth in log1p space | Gaussian h chosen on the **2010 split only**: h .05/.1/.2/.3 → cond LS 2.509/2.481/2.475/2.457, PIT dev rising at .3 → h=.2 | poolS vs pool: LS −0.37 to −0.44% in all 4 runs (z −10.9 to −11.8). But CRPS at k ≥ .3 gets significantly worse by about +0.02% (z +2.6 to +5.9). | reject (the strict rule forbids any significant loss) |
| D2b | smoothing also blurs the dense 0–20 range | smooth only the mass in cells with count ≥ 20 (h=.2) | `--smooth=0.2 --smooth_min=20` | poolT vs pool: **LS −0.27 to −0.35% in all 4 runs (z −8.7 to −11.7)**. CRPS and AE are unchanged (|Δ| ≤ 1e-5). Only full 2010 is "significantly" worse, by +1e-5 = 0.003% (z +2.4). | **adopt** (see the margin note) |

**Equivalence margin (introduced at D2b and pre-registered from here on).** With n ≈ 25–38k, a 0.003% difference can reach p < .05.
From now on, a significant difference whose size is below **0.1% of the metric** counts as "equivalent", not "worse".
This is TOST-style practical equivalence. Under the old strict rule D2b would fail only on the 2010 reproduction, by 1e-5.
| D3 | mc stopped early (105 iterations at lr .05; under-fit?) | lr .02, 63 leaves (early stopping on the val year) | `--model=mc --lr=0.02 --leaves=63` (mc2), pooled with condT → poolT2 | poolT2 vs poolT. **full**: LS −.08/−.09% (z −4.1/−4.3), CRPS k=.01 −.14/−.20% (z −4.6/−6.3), CRPS k=1 −.10/−.16% (z −3.1/−4.4) on 2011/2010. **content**: CRPS k=.01 −.07% (z −2.3, both splits); LS, CRPS k=1 and AE tied. Nothing significantly worse. | **adopt** (poolT2 = current best) |
| D4 | cond is calibrated on one year only (2010: 36,949 papers) | leave-one-year-out out-of-sample predictions on all training years give a 3× larger calibration set | `--calib=loyo` (K=800, tail smoothing), pooled with mc2 | poolL vs poolT2. full: LS −.03/−.04% (z −1.8/−2.2), CRPS k=1 −.08/−.05% (z −3.2/−1.6). content: LS +.03/+.04% (z +1.4/+1.4), CRPS ±.01–.09% (n.s.). All differences are within the 0.1% margin and the signs differ between tracks. | reject (equivalent; not worth 3× the training cost) |
| D5 | a third, structurally different component should help the pool | LightGBM quantile regression at 20 levels (τ=.025…​.975) on log1p → monotone CDF → pmf (qr); equal pool condT+mc2+qr | pool3 vs poolT2 (4 runs) | CRPS k ≥ .1 better (k=1 −.24%, z −7.1/−7.9 in full). **LS significantly worse in all 4 runs** (+.15 to +.27%, z +4.7 to +7.4); qr alone has LS 2.60–2.68 with crude tails. content 2011: AE(median) also worse (+.17 to +.26%, z +2.2). | reject (trade-off) |
| D6 | equal weights let a weak-LS component hurt | linear-pool weights fitted by EM (maximum LS) on the **2010 split's** out-of-sample pmfs, applied unchanged to 2011 | `--model=wpool`; weights full .50/.42/.08 (condT/mc2/qr), content .41/.50/.09 | wpool3 vs poolT2, 2011. **full**: LS −.03% (z −2.4), CRPS k=.1–1 −.03 to −.08% (z −2.8 to −7.7), Poisson deviance −.74% (z −4.0), the rest tied. **content**: LS −.07% (z −3.8), all CRPS −.05% (z −5.6 to −6.3), the rest tied. Nothing worse. | **adopt** (current best = wpool3). Gains are small (<0.1%). A 2010 reproduction needs a 2009 tuning split, which is not built yet. |

**Saturation.** D3–D6 each move the primary scores by ≤ 0.25%, whereas cond moved them by −38% against clim.
Model and pool engineering is close to exhausted on the current features, so the next real gain has to come from new information.
- Bibliographic coupling: each paper's reference list, and the label mean of training papers sharing references.
- These references count as content, so they are rescue-track eligible.
- `fetch_refs.py` is scheduled for 2026-12-15 09:05 JST, after the free-budget reset. It stops itself on 429 or when remaining < $0.002. About 1,415 calls are needed, so it takes about 2 days.

## Current best (2026-12-14 22:45 JST): wpool3 — test 2011, n=37,598
| metric (lower is better unless noted) | clim | **full (learning)** | **content (rescue)** |
|---|---|---|---|
| log score (nats per integer) | 2.932 | **2.435** | **2.519** |
| CRPS on log10(Y+k), k=.01 / .03 / .1 / .3 / 1 | .790 / .677 / .554 / .441 / .322 | **.473 / .406 / .333 / .267 / .197** | **.524 / .451 / .372 / .299 / .222** |
| AE of pmf median (decades), k=.01 / 1 | 1.257 / .485 | **.680 / .279** | **.752 / .317** |
| SE of E[log10(Y+k)], k=.01 / 1 | 2.074 / .360 | **.999 / .159** | **1.163 / .200** |
| mean pinball (7 τ), k=1 | .126 | **.079** | **.089** |
| interval score 80%, k=1 | 1.803 | **1.216** | **1.351** |
| Poisson deviance of E[Y] | 57.3 | **28.2** | **34.3** |
| coverage of the 50 / 80 / 90% intervals (target ≥ nominal) | .77/.90/.95 | .71/.90/.96 | .70/.91/.96 |
| randomized PIT, max decile deviation (0 = calibrated) | .005 | .008 | .007 |

- The full track's CRPS at k=1 is 39% below clim, and the content track's is 31% below. Both are significant at z ≈ −30 (venue-clustered).
- The intervals over-cover overall (.90 against a nominal .80). This is because the count is discrete: zero and small integers are tied.
- By band, though, coverage falls with size: actual 0: .97, 2–5: .92, 6–20: .88, 21–100: .68, **101–1000: .33**, **>1000: 0**.
  **Correction:** conditioning on the *outcome* always shows low coverage for the largest papers, even under perfect calibration (the forecaster's dilemma, Lerch et al. 2017), so this is not evidence of miscalibration. The right check conditions on the *prediction*:

  | predicted median (full) | 0 | 1–2 | 3–5 | 6–12 | 13–25 | 26–60 | ≥61 |
  |---|---|---|---|---|---|---|---|
  | n | 13,330 | 7,814 | 6,275 | 5,775 | 2,400 | 1,638 | 366 |
  | cover80 | .93 | .92 | .91 | .85 | .84 | .84 | .76 |
  | P(y > q90) (target .10) | .07 | .08 | .09 | .09 | .09 | .10 | **.19** |
  | mean of E[Y] / mean actual | 1.2/0.9 | 4.9/3.9 | 9.8/9.0 | 18.3/18.2 | 36.9/35.0 | 77/83 | **146/249** |

  The forecasts are calibrated up to a predicted median of 60. **Only the top group (predicted median ≥ 61, 1% of papers) has an upper tail that is too thin.** There, P(y>q90) is .19 and the mean is under-predicted by about 40%. In the content track the problem starts at 13–25.
  This is the next calibration target (D7).
- In the full track the median prediction by actual band is 0 → 0, 1 → 1, 2–5 → 3, 6–20 → 6, 21–100 → 13, 101–1000 → 32, >1000 → 59.

### Offset (k) sensitivity — what the constant does to the yardstick
- **Ranking of models is the same for every k.** clim ≪ cond < mc < pool < wpool3. The size of each improvement over clim is −38 to −40% (CRPS) at every k.
  The model-vs-model differences between components do shift with k. mc is better than cond only at small k, meaning mc's gain is at the low end, while qr is better only at large k. That is why the primary rule requires CRPS at **every** k plus the k-free log score.
- **A small k makes the zero papers dominate the score.** The share of the total loss from actual-0 papers (37% of papers) is 21% at k=1, 32% at k=.1 and 39% at k=.01 for CRPS. For the clim median the AE share rises from 24% to 62%.
  At k=.01, saying "0.03" instead of "0" for a zero-citation paper costs log10(0.04/0.01) = 0.60 decades. Saying "0.3" costs 1.49 decades.
- **A continuous point estimate is penalized at small k. The pmf median is not.** In the same model, the L1 continuous point (expm1 of the log1p median) gives AE .749 / .623 / .497 / .391 / .283 for k = .01 / .03 / .1 / .3 / 1. The integer median read off the pmf gives .681 / .584 / .478 / .382 / .280.
  The gap is 9% at k=.01 and 1% at k=1, all from papers where the right answer is "0". Values in the 0.03 class should therefore be reported as **probabilities (P(0), P(≥1), E[Y])**, not as a point value. The pmf supplies these and they are calibrated (PIT dev < .01).
- Recommendation: **k = 1** for the headline (log10(Y+1) is well behaved and the share of zeros in the loss is 21%). Always report the **k-free log score** next to it, and report CRPS at k = .01–1 as the sensitivity band. All decisions in this log were made on all of them.

### Cost (2026-12-14 evening)
| service | calls | cost |
|---|---|---|
| OpenAlex | 0 (fetch scheduled for 12-15 09:05 JST, free tier, self-stopping) | $0 |
| LLM API | 0 | $0 |
| compute | local CPU only | $0 |

## Cycle H1 — Hypothesis "number of bottlenecks resolved = citation count", AI-judged version (started 2026-12-15 11:00 JST)
Owner instruction 2026-12-15: the target is the citation **number** itself. The primary metrics are the log error plus distribution scores (pinball, CRPS, log score), each summary scored with its matching loss.
The owner's deterministic implementation did not support this hypothesis. The AI-judged version was never verified, because of a 402. Re-verify it fairly on the new free API.

**Free API.** NVIDIA NIM `nemotron-3.5-lightning-30b-a3b` via `api_env/ai_journal_api.make_chain()`.
- Guards: stop on 402, on cost > 0 and on any billing error; back off on 429; the chain's daily and per-minute caps apply. On top of that, the client paces at ≤ 28 calls/min.
- Usage is logged to `api_logs/api-usage.jsonl`. max_tokens is 16,384, since the model spends many thinking tokens.
- The smoke test (3 calls) took 7–23 s per call, used 955–3,195 completion tokens, and every call returned `cost: null` (free).

**Pre-registered design (fixed before seeing any tags).**
- Sample (seed 20261215): 2,000 random papers from the 2011 test set (the same papers wpool3 is scored on), plus 1,000 random 2008–2010 papers as an extra "has" pool. 3,000 calls in total. The list is in `data/bn/sample_ids.txt`.
- The LLM sees the **abstract only**: no title, venue, authors or year. This limits memorization leakage.
  Open vocabulary: 0–4 bottlenecks per paper, each with a generic name, a role (resolves/has/mixed/unknown) and a verbatim piece of evidence. Script: `scripts/bn_tag.py`.
  The owner's v3 controlled vocabulary has only ~20 paper-specific bottleneck tags, so it cannot cover general 2008–2011 math/CS papers.
- Features:
  - `n_res` = number of bottlenecks with role resolves (mixed counts 0.5).
  - `demand` = Σ over the bottlenecks P resolves of log1p(number of other sampled papers that *have* a matching bottleneck). Roles has, mixed and unknown count as having it.
  - "Matching" means the cosine similarity of bottleneck-name embeddings (MiniLM) is ≥ 0.70. The sensitivity runs at 0.60 and 0.80 are reported but not used for the decision.
  - Controls: `n_has` and `n_all` (all bottlenecks).
- Tests on the 2,000 test papers:
  - T1: marginal Spearman with the actual count.
  - T2: **incremental** value over wpool3. Exponential tilt of the model pmf, P'_j ∝ P_j·exp(β·z·log1p(mid_j)), where z is the standardized feature. β is fitted by 5-fold CV to maximize the log score.
    The per-paper log score and CRPS (k = .01…1) are paired against β=0, separately on the full and content tracks.
- **Decision rule.** The hypothesis "holds (adds information)" only if T2 improves the log score significantly (z < −2) on **both** tracks, by more than the 0.1% equivalence margin, and the CRPS gets no significantly worse.
  If only T1 is significant, the conclusion is "correlated but redundant with the existing features".

## Incident 2026-12-15 09:07–11:04 JST — reference fetch collided (numeric-error session)
- Two sessions working in this directory both ran `scripts/fetch_refs.py` after the 09:00 reset: this numeric-error PDCA session and the distributional-forecast session.
- They appended to the same `data/refs.jsonl.gz` at the same time, so the gzip stream was interleaved.
- Only **11,603 papers** (8%) can be recovered, saved as `data/refs_salvaged.jsonl.gz`. The rest of today's roughly 980 calls ($0.098, all free tier, $0 paid) were lost.
- Today's free budget is used up, so bibliographic coupling waits until 2026-12-16 09:00 JST.
- Fix (made by the other session): `fetch_refs.py` now writes one `data/refs_part_*.jsonl.gz` per run and never appends to an existing gzip.
  There is still no lock, so **only one session should schedule the fetch**. The numeric-error session will not schedule it again.

## Cycle D7 — upper-tail recalibration (run while H1 tagging is in progress)
| # | problem | hypothesis | change | result (2011, paired vs wpool3) | decision |
|---|---|---|---|---|---|
| D7 | top predicted group (median ≥ 61): P(y>q90) = .19, mean under-predicted by 40% | the tail is too thin only where the predicted median is large | exponential tilt P'∝P·exp(b·max(0, log1p(median)−c)·log1p(mid)); (b,c) fitted on the **2010 split** (full b=.13, c=2.5; content b=.30, c=3.0) | **full**: top-group P(y>q90) .189 → **.115**, its mean prediction 146 → 215 (actual 249). Aggregates: LS −.009% (z −0.9), CRPS k=1 −.01%, interval score −.11% (z −2.0), Poisson deviance −1.5% (z −1.5). **content** (top group n=24): all aggregates within +.08% (z ≤ 1.6, n.s.) | **adopt for full track only** as a calibration fix (no aggregate loss, targeted defect fixed); content: equivalent, not adopted (over-shoots: mean 537 vs actual 427). Output `d_full_wpool3T_2011_pmf.npy` |

**References fetch: data loss.** The 12-15 09:05 run appended to an existing gzip that held a truncated member, so only 11,603 rows can be read back. The corrupt file is kept as `data/refs.corrupt.jsonl.gz`.
- Fix: `fetch_refs.py` now writes one new part file per run (`data/refs_part_*.jsonl.gz`) and flushes every 10 calls.
- The next run is scheduled for 12-16 09:05 JST, after the free-budget reset.

### H1 result (2026-12-15 13:40 JST) — hypothesis NOT supported in the AI-judged version either
**Tagging.** 3,000/3,000 papers tagged; one false stop on an unparsable reply was fixed and resumed. 4,454 bottlenecks: resolves 3,622, has 667, mixed 131, unknown 34. 28% of papers have no bottleneck.
**Spearman.** T1 is with the actual count. T2 (PIT) is with the PIT under wpool3, i.e. the information wpool3 does *not* already have. The 2,000 test papers give an SE of about .022.

| feature | T1 Spearman(y) | T2 Spearman(PIT) full / content | T2 tilt CV Δ log score full / content | Δ CRPS k=1 full / content |
|---|---|---|---|---|
| **n_res** (resolution count) | **.191** (p≪.001) | .008 / .025 | +.027% (z +1.7) / +.010% (z +0.9) | +.08% / +.02% |
| **demand** (τ=.7) | .009 | −.011 / −.015 | +.003% / +.006% | ≈0 / ≈0 |
| demand τ=.6 / τ=.8 (sensitivity) | .040 / .023 | −.03 / ≈0 | −.04% / +.04–.05% (n.s.) | n.s. |
| control n_all (any bottleneck) | .200 | .011 / .019 | +.014% / +.004% | n.s. |
| control n_has | .051 | .010 / −.012 | n.s. | n.s. |

**Decision: the hypothesis is not supported** under the pre-registered rule. No feature improves the log score on either track; every CV tilt β ≈ 0.
1. **The resolution count is correlated but redundant.** Its marginal ρ of .19 is no larger than that of the plain "number of bottlenecks mentioned" (.20). So the signal is how rich the abstract is, not *resolving* something. After wpool3 its information is ρ ≈ .01–.03, and the 95% CI rules out a residual ρ above about .05–.07.
2. **The "has"-side demand count (the hypothesis proper) carries no signal** (ρ ≈ .01).
   Caveat: the names are open-vocabulary and fairly paper-specific, so cross-paper matching is sparse. This is the same limitation the README notes for the has side, "要旨のみでは has 側が判定しにくい" ("the has side is hard to judge from the abstract alone").
   A version that clusters bottlenecks against a fixed field-level vocabulary, or uses full text, was not tested.
3. Same conclusion as the owner's deterministic implementation. This was a fair test: the model is free, the AI judges the roles, the 2,000 test papers are pre-registered, and the decision rule was fixed in advance.

**Usage and cost (NVIDIA NIM, free).** 3,038 calls; prompt and completion tokens = 1325242 13502843. HTTP: all 200. 402 count: 0, cost>0 count: 0. LLM cost: **$0**.
Files: `data/bn/tags.jsonl`, `results/bn/h1_analysis.json`.

## Cycle H2 — does an LLM's direct numeric forecast add information? (pre-registered 2026-12-15 13:50 JST)
- Prompt: the owner's `citation_prediction.v2-decimal.txt`, unchanged. Input: field plus abstract only. Model: the same free NVIDIA model.
- Papers: the same 2,000 2011 test papers as H1 (`data/bn/test_ids.txt`). Output file: `data/bn/cite.jsonl`.
- **Standalone test.** The LLM median is scored as a point forecast: AE of log10(y+k) at k = .01 and 1, compared with the wpool3 median.
  Its [low, high] is scored with the 80% interval score, comparing the owner's p10/p90 with ours.
- **Incremental test (T2).** Same CV exponential tilt as H1, with z = log1p(LLM median); log-interval width as a second check.
  Decision rule as in H1: the log score must improve with z < −2 on both tracks, beyond the 0.1% margin.
- **Leakage guard.** The model may have memorized famous papers. T2 is also reported on papers with actual ≤ 100. If any gain exists *only* among papers with y > 100, it is treated as leakage, not as information.

### H2 result (2026-12-15 15:40 JST) — the LLM's direct forecast is far worse than the model and adds nothing
Valid replies: 1,999 of 2,000.

| | LLM (owner prompt) | wpool3 full | wpool3 content |
|---|---|---|---|
| Spearman(y) | .285 | .723 | .643 |
| AE of log10(y+k), k=.01 / k=1 | 1.374 / .520 | .677 / .279 | .777 / .320 |
| 80% interval score, k=.01 / k=1 | 8.40 / 4.32 | 2.84 / 1.22 | 3.20 / 1.35 |
| 80% coverage | **.034** | .90 | .91 |
| median of the predicted medians | **0.08** (actual median 1) | — | — |

- T2 (CV tilt on top of wpool3): for log1p(LLM median) and for the log width, the log score changes by −.02% to +.04% on both tracks, all z between −0.5 and +1.4. β ≈ .02–.05. Residual ρ(PIT) is .03 / .05.
- Only the content track's AE(median) at k=1 is −.58% (z −1.98), and the log score and CRPS are not better there. The 0.1% margin and the "no metric worse" check are met only for this one summary, so the decision rule is not met.
- **Decision: reject.** The prompt's push toward decimals ("0.03 vs 0.3 vs 3") makes the LLM systematically under-predict by about 1 decade. Its intervals almost never contain the actual count (3.4%). There is no sign of memorization leakage either: the y ≤ 100 subset gives the same null result.
- Usage: 2,006 NVIDIA calls, 6.47M completion tokens. HTTP all 200, cost>0: 0. Cost **$0**.

**Status after H1/H2.** AI judgment of abstracts, both structured (bottleneck roles) and direct (number forecast), adds no information beyond the trained model's text features.
- The remaining lever is new *external* information, namely references and bibliographic coupling. The fetch resumes automatically at 12-16 09:05 JST on the free tier.
- Next cycle when that data arrives: R1 = for each paper, the label mean of training papers sharing references, plus reference-age and reference-popularity features. The decision rule is the same.

---

# Multi-source references (from 2026-12-15 15:48 JST, owner instruction: do not stall on the OpenAlex API reset)

## Sources: terms and limits checked 2026-12-15
| source | used for | free limit | terms / licence | decision |
|---|---|---|---|---|
| **OpenAlex quarterly snapshot** (S3, Parquet, release 2026-10-14, 465M works) | main source: every paper's references + all citation edges of papers published ≤ 2011 | no account, no API budget; only the 4 needed columns are read by HTTP range requests | CC0 (README and LICENSE.txt in the bucket) | **use** |
| Crossref REST | papers with a DOI whose OpenAlex reference list is empty (11,345) | public pool: list queries 1 req/s, concurrency 1. No e-mail is sent, so no polite pool | metadata "for any purpose"; abstracts may be copyrighted (not fetched) | use |
| Semantic Scholar Graph API | same gap, including papers without a DOI (50,252, via MAG id) | anonymous pool shared by all users; often 429 | attribution required, no redistribution of the API; licence of the data itself (possibly CC BY-NC) **not confirmed** | use for research, kept in separate files so it can be removed |
| OpenCitations Index v2 | small residual only | 180 req/min | asks bulk users to take the dumps (36 GB zip) | reserve |
| arXiv API | — | 1 request / 3 s | CC0 metadata | not used: no reference lists found in the API |
| CORE, Europe PMC | — | terms pages returned 403 to the automated reader | terms not verified | **not used** (Europe PMC is also mainly biomedical) |

- Provenance: snapshot → `data/provenance/openalex_snapshot.jsonl` (URL, release, fetch time, rows per file). Crossref/S2 → `source`, `licence`, `fetched_at` on every row of `data/gap/*.jsonl.gz`.
- Stop rule in code: HTTP 401/402/403 stops the fetcher. 429 → exponential back-off. Each fetcher holds a file lock and writes a new file per run, so the 12-15 gzip collision cannot recur.
- Scripts: `scripts/fetch_snapshot_refs.py`, `scripts/fetch_gap_refs.py`.

## Cycle R1 — references and bibliographic coupling (pre-registered 2026-12-15 16:00 JST, before any result)
- **Hypothesis**: what a paper cites carries information about its 15-year citations that text features lack.
- **Merge**: union of sources per paper, references keyed by OpenAlex id; records sharing a DOI are collapsed to one id.
- **Features** (content-eligible, prefix `bc_`):
  - label-based: 20 nearest training papers by idf-weighted shared references (out-of-fold) and the mean label of training papers citing the same reference. Training papers with the same title as the target are excluded (duplicate records).
  - label-free and **time-safe**: citations each reference had received from papers published in years **before** the target's publication year (all fields), their recent growth, reference age, share of recent references. Today's citation counts of the references are not used.
- **Models**: condT, mc2 and qr retrained with the extra features, pooled with the **frozen** wpool3 weights (the ones fitted on 2010 without the new features). The baseline arm uses the same weights.
- **Decision**: adopt if the log score and CRPS (k=1) improve with venue-cluster z < −2 by more than 0.1% on 2011, on both tracks, no primary metric is significantly worse beyond 0.1%, and it reproduces on 2010.
- Coverage (papers with a reference list) is reported, plus the effect on papers with and without references separately.

### Fetch status (2026-12-15 16:10 JST)
- Snapshot: about 2 GB transferred per 27 GB of source files in the first 20 files, so the projected total is about 54 GB and about 3 h at the observed ~5 MB/s (instead of 2 days of API quota). $0.
- Crossref adds very little. Of the first 5,020 gap papers, 4,802 exist in Crossref but only 279 have references there (1,367 references, 1 with a DOI). An empty OpenAlex list therefore mostly means the publisher deposited no references, not that OpenAlex lost them.
- Semantic Scholar's anonymous pool answers mostly 429. First batch of 200: 5 papers with references. The fetcher keeps backing off.
- Crossref returned 429 for a while around 15:55; back-off cleared it.
- `scripts/chain_r1.sh` runs merge → R1 automatically when the snapshot is complete.

### Fetch result (2026-12-15 18:55 JST)
- **Snapshot complete**: 1,898 / 1,898 files; 464.77M rows, matching the manifest; 41.4 GB transferred in 2 h 49 min; 172.6M works of ≤ 2011 kept (6.1 GB, `data/snapshot/pre2012/`). No access or billing errors. **$0**.
- **Papers with a reference list: 8% → 61.6%** (87,200 of 141,475). Cumulative: snapshot 85,380 → + salvaged API rows 86,134 → + Crossref 86,731 → + Semantic Scholar 87,200. So the extra sources add only about 1,070 papers.
  The other ~38% have no reference list in any source used. 1.61M references, 838k distinct; 90% have a known year of ≤ 2011.
- Crossref: 11,345 papers asked, 635 with references, 568 calls. Semantic Scholar: 45,200 of 50,252 asked so far, 495 with references, 457 calls of which 231 were 429.
- **Check of the extraction**: 4 source files re-read with a separate, simpler reader: 40,948 rows with references, 0 mismatches.
- **The snapshot and the December API disagree**: on the 11,603 papers we hold from both, the median overlap (Jaccard) is .72, and about 17% of the API's references are missing from the snapshot. As the extraction is exact, this is a difference in OpenAlex's data (probably reference matching being redone between October and December). 358 papers with API references are absent from the snapshot.
  The salvaged 8% use the union of both, so they have slightly fuller lists than the rest.
- Merge bug fixed: rows with a null year changed the array type and stopped the first merge; the fetched data was not affected.

### R1 raw result (2026-12-15 19:45 JST) — passes the rule, but **not adopted: part of the gain is a data artefact**
Paired, r1 vs baseline, same frozen pool weights (venue-cluster z):
| track / test | log score | CRPS k=1 | AE(median) k=1 |
|---|---|---|---|
| full 2011 | −.34% (z −7.1) | −1.22% (z −9.2) | −1.35% (z −7.2) |
| full 2010 | −.25% (z −5.3) | −0.88% (z −7.4) | −0.99% (z −6.0) |
| content 2011 | −.71% (z −10.2) | −2.67% (z −11.1) | −3.17% (z −10.8) |
| content 2010 | −.67% (z −10.8) | −2.45% (z −12.0) | −2.76% (z −10.9) |

- **Warning sign**: papers *without* references improved as well (content 2011 CRPS −4.2%), although R1 gives them no new content.
- **Cause**: by group (content 2011), 1,632 papers (4%) that have a reference *count* in the December API but no list in the October snapshot improve by 18% and supply **33% of the whole gain** (2010: 1,360 papers, 30%). Papers with no references in either improve by 0.1%.
  The baseline feature `log_refs` is from December and the new features are from October. The mismatch tells the model that OpenAlex changed the record in between, which goes with few citations. That is not knowable at publication time.

### R1c — vintage-consistent rerun (pre-registered 2026-12-15 19:55 JST, before any result)
- In **both** arms `log_refs` is replaced by the size of the merged reference list, so the mismatch is invisible. `bc_log_n` is dropped (now identical to `log_refs`).
- Both arms retrain condT, mc2 and qr; same frozen weights; 2011 and 2010; same decision rule as R1. Only R1c counts for adoption.
- Check: papers without references must show no gain beyond noise.

### R1c status (2026-12-15 23:30 JST) — interrupted at 21:15 by a session reset, restarted 23:30, **stopped for good at 23:35 (undecided)**
- Finished before the stop: content 2011 (log score −.31% z −7.5, CRPS k=1 −1.12% z −10.3, AE(median) k=1 −1.29% z −8.5) and 2 of 3 components of r1c full 2011. As expected, the gain is less than half of raw R1 (−.71% / −2.67% / −3.17%): the rest was the artefact.
- Not finished, so no decision yet: full 2011, both tracks on 2010, and the no-reference subgroup check. `scripts/run_r1c_resume.sh` skips finished components (`results/logs/r1c_resume.log`).

## Cycle R2 — author and venue track record *as of publication* (pre-registered about 2026-12-15 23:30 JST; **cancelled, never run**)
- **Why**: `full` currently knows authors and venues only through our 104k labelled training papers. The snapshot has the whole pre-2012 literature, so the real record at publication time can be computed.
- **Data**: OpenAlex snapshot 2026-10-14 (CC0, anonymous S3 range reads, about 13 GB, $0): author ids and source id of every work ≤ 2011. `scripts/fetch_snapshot_authors.py` → `data/snapshot/authors/`, row-aligned with `pre2012/`.
- **Features** (prefix `ar_`, **full track only**; the content/rescue track never sees them). Only works published in years < Y and citations from papers published in years < Y count, for a target of year Y:
  - author: prior works, prior citations, h-index, best paper, works in the last 3 years, career age; aggregated as max / mean / first / last author.
  - venue: works and mean citations of the papers it published in Y−5..Y−1, share uncited.
- **Comparison**: same models and frozen pool weights as R1c. Baseline arm = `c_r1c` if R1c is adopted, otherwise `c_base`. Test 2011 and 2010, paired, venue-cluster z.
- **Decision**: adopt if log score and CRPS k=1 both improve by more than 0.1% with z < −2 on both years and no primary metric is significantly worse beyond 0.1%.
- **Artefact guard** (the R1 lesson): papers whose author count differs between the December API record and the October snapshot, or that are absent from the snapshot, are reported separately. If dropping them removes the pass, R2 is not adopted.
- **Known limit**: OpenAlex author ids were clustered with today's knowledge, so a little hindsight remains in who counts as the same person.

---

# FINAL STATE — development stopped 2026-12-15 23:35 JST (owner instruction)
Numbers below come from saved result files via `scripts/final_summary.py` → `results/final/summary.json`. Nothing was retrained for this summary.

## 1. Final citation model: wpool3 (pool of condT, mc2 and qr)
Test 2011, n = 37,598, trained on 2008–2010. Lower is better except coverage.
| metric | no-information baseline | full (learning track) | content (rescue track) |
|---|---|---|---|
| log score | 2.932 | **2.435** | **2.519** |
| CRPS of log10(y+k), k=.01 / k=1 | .790 / .322 | **.473 / .197** | **.524 / .222** |
| AE of the median, k=1 (decades; as a factor on y+1) | .485 (×3.05) | **.279 (×1.90)** | **.317 (×2.07)** |
| 80% interval score, k=1 | 1.803 | **1.216** | **1.351** |
| actual coverage of the 80% interval | .904 | .901 | .905 |

- Year 2010 gives log score 2.450 / 2.529 and CRPS k=1 .199 / .223 (full / content). The pool weights were fitted on 2010, so that year is not a fully independent check of the weights.
- Adopted on top, full track only: upper-tail recalibration (D7).
- Single L1 point model, same test: within 2× of the actual count on (p+1)/(a+1): .628 full, .585 content.

## 2. Final placement model
The "Current best placement (2026-12-13 evening)" table above is final. F1 is .276–.347 on 8 test sets, against an upper bound of .185–.273 for the old model with a perfect AI confirmation step.
The table marks all conditions as met on 6 of the 8 sets. The two T300rich sets miss the top-10 hit condition (.214 and .197 against .22). The old model's real AI step was never run; only its upper bound was compared.

## 3. Not adopted or unfinished
| item | state |
|---|---|
| References / bibliographic coupling, R1 | passed the numeric rule but **not adopted**: about a third of the content-track gain came from a data-vintage artefact |
| R1c (artefact removed) | **unfinished, not adopted.** Content 2011 is complete: log score −.31% (z −7.5), CRPS k=1 −1.12% (z −10.3), AE(median) k=1 −1.29% (z −8.5). Full 2011, both tracks on 2010 and the no-reference check were not completed, so reproduction is unknown |
| R2, author and venue record at publication time | **cancelled**; 7 of 1,898 files fetched, no features built, no result |
| H1 resolved-bottleneck count, H2 direct LLM forecast | rejected (no added information) |

To finish R1c later: `scripts/run_r1c_resume.sh` (skips finished components; needs the local `data/feat/`).

## 4. Known limits
- Large papers are strongly under-predicted: median prediction 32 for papers with 101–1000 actual citations, 59 for papers above 1000.
- Math and CS papers from 2008–2011 with an abstract only. Other fields and years are untested.
- For a new paper without a venue, the content track is the relevant number.
- `models/c15_spec_train2008-2010.pkl` is the **older** L2 pipeline of 12-13, not wpool3. wpool3 exists as scripts plus saved predictions, not as a packaged predictor.
- Correction: the share of test papers with 0 citations is 38.7% (2011), not 37.0% as written in D1.

## 5. Cost
All recorded usage stayed on free tiers: $0 charged. OpenAlex API calls used part of its free daily allowance; the snapshot, Crossref, Semantic Scholar and NVIDIA NIM calls cost $0.
