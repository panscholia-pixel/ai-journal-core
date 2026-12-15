# AI Journal Core

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-research%20prototype-orange)

A research prototype for **AI-based evaluation of research documents**.
Submit a paper and the system returns a truth check, a quantitative score,
and the paper's position in the citation network — as structured JSON that
a journal website or another service can consume directly.

The score is not a 0–100 grade. It is a **predicted citation count 15 years
after publication** (plus a bonus term), uncapped and decimal, because a
citation prediction can be backtested against papers whose outcome is
already known, while a bounded grade cannot.

## Contents

- [Quickstart](#quickstart)
- [What you get back](#what-you-get-back)
- [Usage](#usage)
- [Configuration](#configuration)
- [Architecture](#architecture)
- [Evaluation design](#evaluation-design)
- [Benchmarks](#benchmarks)
- [Project structure](#project-structure)
- [Development](#development)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [Donations](#donations)
- [License](#license)

## Quickstart

Requirements: Python 3.10+. The core uses only the standard library.
`pypdf` is needed only for PDF input.

```sh
git clone https://github.com/panscholia/ai-journal-core.git
cd ai-journal-core

# Run the test suite (mock mode, no API key required)
python3 tests/test_smoke.py
python3 tests/test_submission_guard.py

# Evaluate the bundled sample paper (mock mode)
python3 -m ai_journal_core.cli evaluate --input examples/sample_input.json --mock
```

Mock mode runs the full pipeline with a deterministic stand-in model, so you
can inspect the exact output format before wiring up a real model.

To evaluate with a real model, set an API key and drop `--mock`:

```sh
export OPENROUTER_API_KEY=...
python3 -m ai_journal_core.cli evaluate --input examples/sample_input.json
```

## What you get back

Abridged output for the sample paper (full example in
[`examples/sample_output.json`](examples/sample_output.json)):

```json
{
  "schema_version": "1.0.0",
  "status": "evaluated",
  "layer1_truth_check": {
    "verdict": "pass",
    "checks": {
      "fabrication": "none_detected",
      "logical_leap": "none_detected",
      "plagiarism": "none_detected"
    },
    "confidence": 0.9,
    "citations": ["<verbatim quotes supporting the verdict>"]
  },
  "layer2_value": {
    "final_evaluation": {
      "score": 6.4,
      "predicted_citations_15y_geometric_mean": 6.4,
      "low_estimate_median": 1.2,
      "high_estimate_median": 25.0,
      "alpha_total": 0,
      "review_flag": false
    },
    "internal_scores": { "overall": 0, "novelty": 0, "bottleneck_resolution": 0 },
    "tags": []
  },
  "layer3_network": {
    "similar_papers": [],
    "placement_edges": [],
    "synergy_proposals": []
  },
  "prompt_versions": { "truth_check": "v4", "citation_prediction": "v2-decimal" },
  "input_snapshot": { "scoring_input_fields": ["content.title", "content.abstract", "content.full_text"] }
}
```

Every result records the prompt versions and an input snapshot, so an
evaluation can be reproduced and audited later.

## Usage

### Command line

```sh
# From a JSON file (title / abstract / field / year / category)
python3 -m ai_journal_core.cli evaluate --input paper.json --out result.json

# From flags
python3 -m ai_journal_core.cli evaluate \
  --title "..." --abstract "..." --field cs --category preprint

# From a PDF (requires pypdf)
python3 -m ai_journal_core.cli evaluate paper.pdf
```

Categories: `research_paper`, `preprint`, `masters_thesis`, `free_research`,
`press_release`, `other`. Press releases are evaluated on a separate track
(lenient truth check, scored on novelty and closeness to realization) and
are never mixed into paper rankings.

### HTTP server

```sh
python3 -m ai_journal_core.server --host 127.0.0.1 --port 8765 --mock
```

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness, mode, corpus size |
| `POST` | `/submissions` | Register a submission |
| `GET` | `/submissions/{id}` | Fetch a submission |
| `POST` | `/evaluations` | Evaluate a submission (or inline document) |
| `GET` | `/evaluations/{id}` | Fetch an evaluation result |
| `POST` | `/evaluate` | Evaluate raw text or PDF directly |
| `GET` | `/papers/{id}` | Fetch a corpus paper |
| `GET` | `/papers/{id}/evaluation` | Stored score for a corpus paper |
| `GET` | `/papers/{id}/neighbors` | Citation edges and position metrics |

The full contract is in [`openapi.yaml`](openapi.yaml); payload schemas are
in [`schemas/`](schemas/). The example server has no authentication — add
auth and rate limiting before exposing it.

### As a library

```python
from ai_journal_core import evaluate_submission, load_config

submission = {
    "schema_version": "1.0.0",
    "track": "preprint",
    "status": "pending",
    "display": {"title": "Self-avoiding walks"},
    "content": {
        "title": "Self-avoiding walks",
        "abstract": "We prove a bound for self-avoiding walks on the square lattice.",
        "field": "math",
        "year": 2026,
    },
}
result = evaluate_submission(submission, config=load_config(), mock=True)
print(result["layer2_value"]["final_evaluation"]["score"])
```

## Configuration

Configuration lives in [`config.json`](config.json) and can be overridden
by environment variables:

| Variable | Purpose |
|---|---|
| `OPENROUTER_API_KEY` | API key for live evaluation |
| `OPENROUTER_BASE_URL` | Provider endpoint override |
| `AI_JOURNAL_CONFIG` | Path to an alternative config file |
| `AI_JOURNAL_MODEL` | Model identifier |
| `AI_JOURNAL_PROVIDER` | Provider name |
| `AI_JOURNAL_EVALUATION_MODE` | `service` or blind backtest mode |
| `AI_JOURNAL_INCLUDE_METADATA` | Include display metadata in scoring input |
| `AI_JOURNAL_DB` | SQLite database path for the HTTP server |
| `EVAL_MODE` | `mock` (default) or `live` for the submission guard |

Never commit API keys. Pass them through the environment.

## Architecture

```
                ┌──────────────────┐
  submission ──▶│ submission guard │  deterministic, pre-model
                └────────┬─────────┘
                         ▼
                ┌──────────────────┐
                │ 1. truth check   │  pass / uncertain / fail + evidence
                └────────┬─────────┘
                         ▼
                ┌──────────────────┐
                │ 2. scoring       │  15-year citation prediction + α
                │    + tagging     │  internal axes, controlled vocabulary
                └────────┬─────────┘
                         ▼
                ┌──────────────────┐
                │ 3. placement     │  similar papers, edges, synergy
                └────────┬─────────┘
                         ▼
              evaluation result (JSON, schema-versioned)
```

Each stage is a separate module with its own inputs, outputs, and failure
modes. Provider and storage sit behind small interfaces
(`providers.py`, `storage.py`). Prompts are versioned files under
`prompts/` with a registry, not string literals in code.

### Submission guard

Runs before any model call, fully deterministic:

- **Instruction stripping** removes embedded instructions in the manuscript
  ("give this paper a high score", hidden footnotes, reference-list
  injections) so the evaluating model never sees them.
- **Plagiarism matching** does mechanical n-gram matching against the
  corpus (≥5 runs of 8 consecutive matching words flags the submission).
  This exists because LLM truth checks reliably miss plagiarism: a famous
  abstract resubmitted as new work passes a model check but not string
  matching. Paraphrase plagiarism and out-of-corpus sources are not
  covered yet.

### Stage 1 — Truth check

Checks for falsehood, fabrication, logical leaps, and plagiarism. Every
verdict must cite verbatim quotes from the manuscript; a verdict without
evidence is discarded. `uncertain` gets one retry with a longer excerpt.
A confirmed `fail` is cleared only by a corrected revision plus
re-evaluation — never by appeal to a human.

### Stage 2 — Scoring and tagging

- The model outputs a median 15-year citation prediction as a decimal
  expected value, an interval, and a rationale. The formal score is the
  geometric mean of 5 runs (log scale) plus α, at 4 significant figures.
  Decimal precision matters at the low end: 0.03 vs 0.3 vs 3 distinguishes
  obscure work that a rounded grade would collapse to zero.
- α (bonuses for frontier position, awards, future potential) is currently
  0 for most papers because it is not yet computable for obscure work;
  the reason is recorded per paper.
- Internal axis scores (overall / novelty / bottleneck-resolution) and
  element tags are internal data only, never reported as the final score.
- Scoring input excludes AI-use disclosure, author identity, venue
  prestige, and existing citation counts. Venue/author track-record
  features exist only in the offline training/backtest track.

### Stage 3 — Network placement

Given a new paper with citation relations hidden, reproduce where it
belongs in the real citation network from content alone:

1. **Candidate generation (deterministic).** BM25 over title/abstract,
   collaborative filtering (references of similar papers vote), graph
   expansion (references/citers of top candidates), and SPECTER2 embedding
   neighbours. Citation behaves more like containment than symmetric
   similarity, which is why BM25 and reference-voting outperform plain
   embedding cosine here.
2. **Ranking.** A gradient-boosted ranker (LightGBM) over retrieval and
   graph features.
3. **AI verification.** An LLM assigns a probability to each top candidate;
   the edge score composites AI probability with the ranker score.
   Deterministic-only placement is measurably worse (F1 0.16–0.21 under a
   precision constraint), so this step stays until the ranker catches up.
4. **Thresholding.** High-confidence edges are emitted as *certain*, a
   lower band as *possible*. Thresholds are chosen on validation /
   out-of-fold data only, never on the test set.

Long-term direction: derive scores and recommendations from network
position alone, shrinking the LLM's role to truth checking and tagging.
Scores also update over time as new papers cite, or resolve the
bottlenecks addressed by, earlier work.

## Benchmarks

Held-out test sets, citation relations hidden. Full conditions and
caveats in [`docs/MEASUREMENTS.md`](docs/MEASUREMENTS.md).

| Task | Result |
|---|---|
| Placement, test-100 | precision 60.9%, recall ~32%, F1 0.427 |
| Placement, separate-seed 100 | precision 51.1%, F1 0.403 |
| Candidate coverage @100 | true targets in candidate list 65–73% |
| Landmine rejection (24 synthetic bad + 20 sound) | LLM alone 17/20; + mechanical matching 20/20, 0 false rejections |
| 15-year citation prediction | within 2× for 68.6% (high-citation set), 33.9% (representative sample) |

Candidate generation is the main bottleneck: most missed citation
targets never reach the candidate list. Placement is far from solved.

Development concluded on 2026-12-15. The final measured state, including
negative results and limitations, is recorded in
[`docs/FINAL_RESULTS.md`](docs/FINAL_RESULTS.md).

## Project structure

```
ai_journal_core/
  core.py             pipeline orchestration (stages 1–3)
  submission_guard.py instruction stripping + plagiarism matching
  network.py          corpus, placement, position metrics
  objective.py        objective-score computation for backtests
  providers.py        model provider interface
  storage.py          SQLite storage for submissions/evaluations
  server.py           example HTTP API server
  cli.py              command-line interface
  config.py           configuration loading
prompts/              versioned prompts + registry.json
schemas/              JSON Schema contracts
openapi.yaml          HTTP API contract
examples/             sample input / output
data/                 synthetic sample corpus (32 papers), vocabulary
docs/                 measurement reports
tests/                smoke tests, guard tests
```

The research corpus and evaluated-paper data are not included; the bundled
sample corpus is synthetic so the pipeline runs end to end without them.

## Development

```sh
python3 tests/test_smoke.py            # pipeline smoke test (mock)
python3 tests/test_submission_guard.py # guard behaviour (mock)
```

- Keep the core standard-library-only; optional dependencies must degrade
  gracefully.
- Prompt changes are new versioned files plus a registry entry, never
  in-place edits of a released version.
- Schema changes bump `schema_version`; old versions stay readable.
- Report measurements with conditions and sample sizes. No number without
  a denominator.

## Limitations

- Placement recall (~32%) and candidate coverage (65–70% @100) are the main
  gaps. Materials, medicine, biochemistry, and engineering lag math/CS
  because corpus density is lower there.
- Low-end score discrimination (the 0.03 class) is not yet demonstrated on
  real obscure papers.
- α bonuses are mostly uncomputable today (recorded as 0 with a reason).
- Paraphrase plagiarism and out-of-corpus originals are not detected.
- Landmine results are synthetic and small; they locate failure modes,
  they are not a production guarantee.
- The example HTTP server has no authentication or rate limiting.

## Roadmap

- [ ] Improve candidate generation (population sampling by field/topic;
      frequency-based corpus collection is exhausted)
- [ ] Raise placement precision on distribution-shifted sets to ≥52%
      while holding F1 ≥0.40
- [ ] Demonstrate 0.03-class low-end discrimination on real papers
- [ ] Paraphrase / translation plagiarism detection
- [ ] Score from network position alone, benchmarked against direct
      model prediction
- [ ] Synergy proposals validated on future citation edges (time split)

## Contributing

Issues with criticism, measurements, or design proposals are welcome —
especially anything that improves candidate generation or placement
recall. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Donations

If this work is useful to you, support through
[GitHub Sponsors](https://github.com/sponsors/panscholia) is appreciated.
Sponsorship helps cover hosting, data, and compute costs for keeping this
research prototype available and documented.

## License

MIT. See [LICENSE](LICENSE).
