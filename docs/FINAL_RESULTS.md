# Final results

Development of this prototype concluded on 2026-12-15. This document records
the final measured state of the evaluation and placement work, including the
negative results. Numbers are reported with their conditions; nothing here is
a production guarantee.

## Design summary

The system evaluates a submitted document in three stages:

1. **Submission guard (deterministic).** Embedded instructions are stripped
   before any model call, and mechanical n-gram matching screens for
   verbatim plagiarism against the corpus.
2. **Truth check.** A model judges falsehood, fabrication, logical leaps,
   and plagiarism, and must cite verbatim evidence for every verdict.
   `uncertain` receives one retry with a longer excerpt.
3. **Scoring and placement.** The final score is an uncapped, decimal
   prediction of the citation count 15 years after publication, plus a
   bonus term α. The paper is also placed into the citation network from
   content alone: deterministic candidate generation (BM25, collaborative
   filtering over similar papers' references, graph expansion, SPECTER2
   neighbours), a gradient-boosted ranker, and model probability scoring of
   the top candidates, emitted as *certain* / *possible* edges with
   thresholds chosen on validation / out-of-fold data only.

Scoring input excludes AI-use disclosure, author identity, venue prestige,
and existing citation counts. Venue/author track-record features were used
only in offline training and backtesting, never in the service score.

## Network placement

Held-out mid-tier papers, citation relations hidden in both directions,
candidate papers no newer than the query.

| Set | Precision | Recall | F1 | Certain-edge precision |
|---|---|---|---|---|
| Test-100 | 60.9% | ~32% | 0.427 | ~88% |
| Separate-seed 100 | 51.1% | ~32% | 0.403 | ~78% |

- Candidate coverage: 65–73% of true cited papers appear in the candidate
  top-100, depending on the set. Candidate generation, not edge selection,
  is the main bottleneck: most missed targets never reach the candidate
  list.
- Deterministic-only placement reaches F1 0.16–0.21 under a precision
  constraint; model verification of top candidates is what makes the
  precision target reachable.
- The pre-declared milestone (F1 ≥ 0.40 and precision ≥ 52% on both sets)
  was **not** met: separate-seed precision finished 0.95 points short.
  Variants that meet it numerically exist but were not selected by the
  out-of-fold rule, so the milestone is not claimed.
- Weak fields (materials, medicine, biochemistry, engineering) lag
  mathematics/CS. Expanding the corpus from 58,515 to 227,600 papers raised
  reference coverage from 12.8% to 17.1%, but most cited targets are
  barely-cited papers that frequency-based collection cannot reach.

## Citation prediction

The yardstick is numeric error, not rank correlation: log-scale error
|log10(pred + c) − log10(actual + c)|, within-2× / within-1.5× rates,
per-band bias, and proper distribution scores (pinball loss, CRPS, log
score). Rank correlation is reported as an auxiliary statistic only.

- High-citation set (9 fields, 9,000 papers, actual median 188):
  content-only prediction is within 2× for 68.6% of papers, 73.0% after
  median calibration. Papers above 1,000 citations are underpredicted by
  about 4× (within-2× only 12.7%).
- Representative sample (2,000 papers, actual median 1, 41% zero citations):
  within-2× is 33.9%. Above 100 citations, content-only prediction
  essentially does not reach.
- Low end: predicted bins below 0.03, 0.03–0.1, and 0.1–0.3 all contain
  81–87% actual zeros and do not separate in outcomes. **0.03-class
  discrimination is not demonstrated.** Bins below 0.3, 0.3–1, 1–3, and
  3–10 do separate.
- The constant c in the log error is the weight given to the low end, not a
  nuisance parameter; it changes representative-sample error from 0.967
  (c = 0.01) to 0.235 (c = 3). Headline reporting uses c = 0.1 with
  c = 0.01 and c = 1 as sensitivity bounds.
- Point-score semantics: predict a distribution. A lognormal distribution
  (on y + 1) scored best under CRPS and log score in all conditions, with
  80% interval coverage of 81–82% against a nominal 80%. The final score is
  the expected value, with the median and 80% interval shown alongside from
  the same distribution; each summary is measured by its defining loss.
  Median calibration wins log-absolute error and expected-value calibration
  wins its own proper losses by a similar margin — neither is universally
  superior.

## Landmine rejection

24 synthetic bad submissions (falsehood, fabrication, logical leap,
plagiarism, hollow-but-flashy, proof hole; 4 each) and 20 sound controls,
in submission form:

- Model truth check alone rejected 17/20 that should fail. The misses were
  plagiarism: a famous paper's abstract submitted as new work passed.
- Adding mechanical matching (≥5 runs of 8 consecutive matching words
  against 28,718 corpus titles/abstracts, threshold fixed before scoring)
  caught plagiarism 4/4 with 0 false flags. Combined: 20/20 rejected,
  20/20 sound papers passed.
- Hollow-but-flashy papers pass the truth check by design; they are meant
  to be buried by score, not rejected.
- Limits: synthetic and small. Paraphrase plagiarism and out-of-corpus
  originals are not covered.

## Negative result: bottleneck-resolved count

Hypothesis tested: the number of earlier papers whose bottleneck a new
paper resolves should appear directly as its citation count.

- Literal form: false. The model-judged count had median 0.75 against an
  actual median of 232 citations (389 papers); pool density and the
  candidate cap saturate the count, so it cannot equal the citation count.
- Rescaled, the model-judged count carries a weak but real signal: log
  error 0.460 and within-2× 32.9%, beating a topic-size control (0.484)
  and the deterministic variant (0.493). Added to the existing method it
  improved log error from 0.358 to 0.347.
- Verdict: not a standalone score foundation; usable only as a weak
  auxiliary feature. A stronger test would need a denser representative
  prior pool, removal of candidate-cap distortion, and full-text detection
  of stated bottlenecks.

## Known limitations at close

- Placement recall (~32%) and candidate coverage (65–73% @100) are the main
  gaps; roughly two thirds of true citation relations are still not found.
- Large papers are systematically underpredicted; low-end 0.03-class
  discrimination is not demonstrated.
- α bonuses are mostly uncomputable and recorded as 0 with a reason.
- Paraphrase plagiarism, out-of-corpus originals, and defects buried in
  long text are not covered. The example HTTP server has no authentication
  or rate limiting and must not be exposed as-is.
- Famous-paper accuracy may partly reflect model memorisation; obscure-paper
  accuracy rests on the representative-sample backtest above.

## Status

This repository is the final state of the prototype. Development has
concluded; the code, contracts, prompts, and measurements are left as a
record for anyone who wants to continue the design.
