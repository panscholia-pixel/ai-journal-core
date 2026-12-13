# AI Journal Core

An evaluation pipeline for research documents. Given a paper (title, abstract, body),
it returns:

1. A **truth check** — pass / uncertain / fail, with verbatim evidence quotes.
2. A **score** — predicted citation count 15 years after publication, plus a bonus term.
   Uncapped, decimal (0.03, 0.3, and 3 are meaningfully different scores), with an
   uncertainty interval and a written rationale.
3. **Network placement** — where the paper sits in the existing citation network:
   similar papers, likely citation edges (split into *certain* and *possible*),
   and synergy candidates (papers that would combine well with it).

There is no accept/reject decision. Output is a continuous score plus structured
metadata, designed to be consumed by a journal website or another service over a
versioned JSON contract.

## Design

The system is three stages. Each stage is a separate module with its own inputs,
outputs, and failure modes, so any stage can be replaced without touching the others.

```
submission ──▶ guard ──▶ stage 1: truth check ──▶ stage 2: scoring + tagging
                                                        │
                                                        ▼
                                              stage 3: network placement
                                                        │
                                                        ▼
                                        evaluation result (JSON, schema-versioned)
```

### Submission guard (`submission_guard.py`)

Runs before any model call, fully deterministic:

- **Instruction stripping.** Removes embedded instructions in the manuscript
  ("give this paper a high score", hidden footnotes, reference-list injections)
  so the evaluating model never sees them.
- **Plagiarism matching.** Mechanical n-gram matching against the corpus
  (≥5 runs of 8 consecutive matching words flags the submission). This exists
  because LLM truth checks reliably miss plagiarism — a famous abstract
  resubmitted as new work passes a model check but not string matching.
  Paraphrase plagiarism and sources outside the corpus are not covered yet.

### Stage 1: Truth check

An LLM checks for falsehood, fabrication, logical leaps, and plagiarism.
Every judgement must cite verbatim quotes from the manuscript; a verdict
without evidence is discarded. `uncertain` verdicts get one retry with a
longer excerpt before they are final. A confirmed `fail` can only be cleared
by submitting a corrected revision and re-running evaluation.

Press releases are a separate category with a deliberately lenient truth
check (scored on how groundbreaking the claim is and how close it is to
realization), and are never mixed into paper rankings.

### Stage 2: Scoring and tagging

The final score is a **15-year citation prediction + α**, not a 0–100 grade.
Rationale: a bounded grade depends heavily on which model produced it and
cannot be checked against reality; a citation prediction can be backtested
against papers whose 15-year outcome is already known.

- The model outputs a median prediction as a decimal expected value, an
  interval, and a rationale. The formal score is the geometric mean of
  5 runs (on a log scale) plus α, kept to 4 significant figures.
- α (bonuses for venue, frontier position, awards, future potential) is
  currently 0 for most papers because it is not yet computable for obscure
  work; the reason is recorded per paper in the output.
- Internal axis scores (overall / novelty / bottleneck-resolution, 0–100)
  and element tags from a controlled vocabulary are kept as internal data
  only. They are never reported as the final score.
- AI-use disclosure, author identity, venue prestige, and existing citation
  counts are excluded from scoring input. Venue/author track-record features
  exist only in the offline training/backtest track, kept separate from the
  production scoring path.

### Stage 3: Network placement

Goal: given a new paper with its citation relations hidden, reproduce where
it belongs in the real citation network, using content alone. This is the
hardest part of the system and the main research focus. Current architecture:

1. **Candidate generation (deterministic, no LLM).** Several retrievers vote:
   BM25 over title/abstract, collaborative filtering (references of similar
   papers vote for candidates), graph expansion (references/citers of top
   candidates), and SPECTER2 embedding neighbours. Citation behaves more
   like containment than symmetric similarity, which is why BM25 and
   reference-voting beat plain embedding cosine here.
2. **Ranking.** A gradient-boosted ranker (LightGBM) scores candidates from
   retrieval and graph features.
3. **AI verification.** An LLM assigns a probability to each top candidate.
   The final edge score is a composite of the AI probability and the
   deterministic ranker score. Deterministic-only placement is measurably
   worse (F1 0.16–0.21 under a precision constraint), so this step stays
   until the ranker catches up.
4. **Thresholding.** Edges above a high threshold are emitted as *certain*,
   a lower band as *possible*. Thresholds are selected on validation /
   out-of-fold data only, never on the test set.

Long-term direction: as placement accuracy improves, derive scores and
recommendations from network position alone, and shrink the LLM's role to
truth checking and tagging. Scores also update over time ("living
evaluation") as new papers cite or resolve the bottlenecks a paper addresses.

### Contracts and versioning

- Input/output are defined by JSON Schema (`schemas/`) and an OpenAPI spec
  (`openapi.yaml`). Breaking changes bump the schema version; old versions
  stay readable.
- Prompts are versioned files (`prompts/`, with `registry.json`), not string
  literals in code. Every evaluation records an input snapshot and the
  prompt versions used, so results are reproducible.
- The model provider and storage layers sit behind small interfaces
  (`providers.py`, `storage.py`) so either can be swapped.

## Measured performance

Full conditions and caveats in [docs/MEASUREMENTS.md](docs/MEASUREMENTS.md).
Headlines, all on held-out test sets with citation relations hidden:

- **Placement:** precision 59.2% / F1 0.423 on test-100; precision 50.2% /
  F1 0.407 on a separate-seed 100. True citation targets appear in the
  candidate top-100 about 65–70% of the time; recall is ~32%. Candidate
  generation is the current bottleneck — most missed targets never reach
  the candidate list. Far from 100%; this is the active research problem.
- **Landmine rejection:** on 24 synthetic bad papers (falsehood, fabrication,
  logical leap, plagiarism, hollow-but-flashy, proof hole) + 20 sound
  controls, the LLM truth check alone rejected 17/20 that should fail
  (misses concentrated in plagiarism). Adding mechanical matching:
  20/20 rejected, 20/20 sound papers passed, no false rejections.
  Synthetic and small — not a production guarantee.
- **15-year prediction:** rank correlation 0.672 from content alone.
  Adding venue/author track record raises it to 0.699, but those features
  are training/backtest-only by design (see Stage 2).

## Quickstart

Python 3.10+, standard library only (optional `pypdf` for PDF input).

```sh
# Tests — no API key needed, mock mode
python3 tests/test_smoke.py
python3 tests/test_submission_guard.py

# Evaluate one paper (mock)
python3 -m ai_journal_core.cli evaluate --help
```

Mock mode is a deterministic heuristic for development and contract testing.
Live mode calls an LLM API:

```sh
EVAL_MODE=live OPENROUTER_API_KEY=... python3 -m ai_journal_core.cli evaluate ...
```

The live path currently uses a free endpoint only and checks `usage.cost`
on every response, stopping immediately if a charge appears. Pass keys via
environment variables; never commit them.

## Repository layout

```
ai_journal_core/   pipeline: guard, truth check, scoring, placement, server, CLI
prompts/           versioned prompt files + registry
schemas/           JSON Schema contracts (submission, evaluation result, edges, ...)
openapi.yaml       HTTP API contract
examples/          sample input / output
data/              synthetic sample corpus (32 papers) + controlled vocabulary
docs/              measurement reports with conditions and limitations
tests/             smoke tests + guard tests (mock mode)
```

Not included: the research corpus, evaluated-paper data, API keys, or any
personal data. The sample corpus is synthetic so the pipeline runs end to end
without them.

## Status and limitations

- Placement recall (~32%) and candidate coverage (65–70% @100) are the main
  gaps. Weak fields (materials, medicine, biochemistry, engineering) lag
  math/CS because corpus density there is lower; most cited targets are
  barely-cited papers, so frequency-based corpus collection is exhausted
  and population sampling by field/topic is next.
- Low-end score discrimination (the 0.03 class) is not yet demonstrated on
  real obscure papers.
- α bonuses are mostly uncomputable today and recorded as 0 with a reason.
- Paraphrase plagiarism and out-of-corpus originals are not detected.
- The example HTTP server has no authentication. Do not expose it publicly
  as-is; add auth, rate limits, and a cost cap first.

## Contributing

Issues with criticism, measurements, or design proposals are welcome —
especially anything that improves candidate generation or placement recall.
See [CONTRIBUTING.md](CONTRIBUTING.md).

## Donations

If this work is useful to you, GitHub Sponsors support is appreciated
(button appears once the Sponsors profile is approved).

## License

MIT. See [LICENSE](LICENSE).
