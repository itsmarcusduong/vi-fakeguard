# Evaluation rules

## Data
| Item | Value | Source |
|---|---|---|
| Dataset | `tranthaihoa/vifactcheck` | Hugging Face dataset card |
| Licence | MIT (card) | card, checked 2026-12-11 |
| Labels | 0 Supported, 1 Refuted, 2 Not Enough Information | card, checked 2026-12-11 |
| Size | 7,232 claims; train 5,062 / dev 723 / test 1,447 | paper table 9 (arXiv 2412.15308v1) |
| Revision | not pinned yet (M2) | - |

Open points, to be settled by the M2 audit and not assumed:
- The paper does not say whether splits are separated by article.
- The paper states two different split ratios (6:2:2 and 7:1:2).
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
