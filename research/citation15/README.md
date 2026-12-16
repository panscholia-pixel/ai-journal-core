# Citation-15 research: final results (2026-12-15)

Experiments behind two parts of AI Journal Core: predicting a paper's citation count 15 years after publication, and placing a paper in the citation network.

- **Start here:** the "FINAL STATE" section at the end of `docs/PDCA_LOG.md`. Machine-readable numbers: `results/final/summary.json`.
- `docs/` is the experiment log, including rejected and unfinished work.
- `scripts/` and `src/` hold the code; `results/` holds metrics as JSON.

## Headline (test year 2011, 37,598 math and CS papers, trained on 2008–2010)
| | full track | content track | no-information baseline |
|---|---|---|---|
| typical error of the median, as a factor on count+1 | ×1.90 | ×2.07 | ×3.05 |
| CRPS, log10(count+1) | .197 | .222 | .322 |
| log score | 2.435 | 2.519 | 2.932 |

The content track uses no venue, author or institution information. Highly cited papers are strongly under-predicted on both tracks.

## Not included
- Data, embeddings, feature dumps, per-paper predictions and model files. Sources are OpenAlex (CC0), Crossref and Semantic Scholar; the fetch scripts are in `scripts/`. Semantic Scholar data is not redistributed here. OpenAlex changes over time, so a new fetch will not match these numbers exactly.
- `api_env`, the LLM provider wrapper imported by `scripts/bn_tag.py`.

Scripts run from this folder with Python 3.14, numpy, scipy, scikit-learn and lightgbm. SPECTER2 embedding also needs torch, transformers and adapters; the snapshot scripts need pyarrow and requests.
No API keys are stored here.
