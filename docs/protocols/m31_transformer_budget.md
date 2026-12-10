# Protocol M3.1: claim-only XLM-R with a larger training budget

Merged before the run (issue #12). Amendments are appended with a date.

## Why
In M3 (`results/m3_transformer.json`) every seed of B3 selected the last allowed epoch (4) and its
training loss was still near that of a uniform guess. M3 therefore did not measure what a claim-only
transformer can reach. This is a new experiment with its own rule; M3's results are not changed.

## Question
With more training, does XLM-R reading only the claim beat the TF-IDF claim baseline B1?

## One factor changed
Epochs 4 -> 15. Everything else as in M3: `FacebookAI/xlm-roberta-base` at revision `e73636d`
(the one M3 used), lr 2e-5, batch 32, max length 128, linear schedule with 10% warmup (over the new
number of steps), weight decay 0.01, seeds 13, 42, 87, epoch selected per seed on dev (tie: earlier).
Name: B3e.

## Reproduction gate
Before the new runs, seed 13 is retrained with the M3 configuration. Its dev macro-F1 must be within
0.01 of M3's 0.4905; otherwise the run stops and reports FAILED (GPU training is not bit-exact, so an
exact match is not required).

## Comparisons (test once per seed; B3e represented by the median-dev seed)
| Comparison | Rule |
|---|---|
| B3e - B1 on test | B3e beats the claim-only TF-IDF only if the article-level 95% interval is above 0 |
| B3e - B3 on test | effect of the budget alone |

## Effect on M4
M4's claim-only reference becomes B3e if B3e - B1 on **dev** has an interval above 0; otherwise it
stays B1 (M3 rule: a tie goes to the simpler system).

## Stop condition
If seeds again select the last epoch (15), this is reported and M3.1 ends; no further budget search.

## Constraints and invalid run
One Kaggle T4 run, under 1 hour. Invalid: gate failure, dataset or split mismatch, missing seeds or
per-row predictions.
