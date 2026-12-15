# GitHub Sponsors profile draft

This is a draft for the `panscholia` GitHub Sponsors profile. It is kept in
the repository so the public wording stays next to the code it describes.
The Sponsors application itself (payout account, tax forms, two-factor
authentication) must be completed by the account owner on GitHub.

## Profile description

AI Journal Core is an open research prototype for evaluating research
documents by content: a truth check with verbatim evidence, an uncapped
decimal score defined as a predicted citation count 15 years after
publication, and placement of the paper into the citation network from its
content alone. Scoring input excludes author identity, venue prestige,
existing citation counts, and AI-use disclosure, so work from any producer
is judged on the same terms.

The design and its measured state — including the negative results — are
documented in this repository. Placement reaches F1 0.427 on a held-out
test set (0.403 on a separate-seed set); content-only citation prediction
lands within 2× for 68.6% of a high-citation set and 33.9% of a
representative sample; low-end discrimination at the 0.03 level is not yet
demonstrated. See `docs/FINAL_RESULTS.md` for the full numbers and limits.

Sponsorship helps cover the practical costs around the project: hosting,
data access, and compute for evaluation runs. It does not buy influence
over scores or rankings — the evaluation is designed so that no sponsor,
author, or venue can move a result.

## Suggested tiers

| Tier | Description |
|---|---|
| $3 / month | Supporter. Helps keep the prototype hosted and documented. |
| $10 / month | Regular supporter. Covers a share of data and compute costs for evaluation runs. |
| $25 / month | Sustaining supporter. Helps fund larger backtests and corpus expansion. |
| $50 / month | Patron. Substantial help toward hosting and compute; listed in the acknowledgements if you wish. |

One-time sponsorships of any amount are also welcome.

## What sponsorship does not do

- It does not affect the score, ranking, or visibility of any paper.
- It does not grant review priority or a different evaluation standard.
- It is not a purchase of the software; the code is MIT-licensed and free
  to use regardless of sponsorship.
