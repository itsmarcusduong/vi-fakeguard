# Evaluation rules

## Data
| Item | Value | Source |
|---|---|---|
| Dataset | `tranthaihoa/vifactcheck` | Hugging Face dataset card |
| Licence | MIT (card) | card, checked 2026-12-11 |
| Labels | 0 Supported, 1 Refuted, 2 Not Enough Information | card, checked 2026-12-11 |
| Size | 7,232 claims; train 5,062 / dev 723 / test 1,447 | paper table 9 (arXiv 2412.15308v1) |
| Revision | `2df623632299a3459ad95feeff9ac67d7205a42a` | M2 run 48642653673 |
| Split | article-disjoint re-split, ids in `results/m2_split.json` | ADR-0003 |

Findings of the M2 audit (`results/m2_audit.json`):
- The published splits are not separated by article: 99% of test rows come from articles that are
  also in train. Models are trained and selected on the article-disjoint split of ADR-0003.
- Refuted claims were written by editing evidence-based statements, so wording alone may reveal
  the label. No claim-only baseline is reported in the paper.

## Metrics
- Primary: macro-F1 over the three labels. Secondary: accuracy and per-label F1.
- Differences: paired bootstrap that resamples whole articles, 2,000 resamples, 95% interval.
  An interval that contains 0 is a tie.

## Rules
- Choose on dev. Test runs once per milestone, for the configuration chosen on dev.
- A protocol in `docs/protocols/` is merged before its run.
- Every number in the README comes from a file in `results/` produced by a recorded commit.
- Published numbers from the paper are context, not a target: they are comparable only after the
  split and input format are shown to match.
