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

## Amendment 1 (2026-12-11, after a failed gate; merged before the re-run)
Run [48654501925](https://github.com/itsmarcusduong/vi-fakeguard/actions/runs/48654501925) stopped at
the reproduction gate: seed 13 with the M3 configuration gave dev macro-F1 0.5011 against M3's
0.4905 (difference 0.0106, limit 0.01). No 15-epoch model was trained. The numbers come from the
Actions log; the workflow does not commit output when the kernel fails.

Cause, not verified: GPU training was not deterministic (mixed precision, cuDNN/cuBLAS kernels,
possibly a different Kaggle image). The 0.01 limit was set without measuring that noise; M3's seeds
differ by up to 0.09 on dev.

Changes, decided before any new run:
- Deterministic kernels for every M3.1 training run (`torch.use_deterministic_algorithms`,
  cuDNN deterministic, `CUBLAS_WORKSPACE_CONFIG=:4096:8`).
- New gate: seed 13 with the M3 configuration is trained twice in the same job; the two runs must
  give identical dev predictions. The difference from M3's 0.4905 is reported, not used to pass or
  fail, because M3 ran without deterministic kernels.
- Everything else (15 epochs, seeds, selection, comparisons, effect on M4) is unchanged. B3e now
  differs from B3 in epochs and in deterministic kernels; the latter is not expected to change
  scores beyond seed noise, and this is stated in the report.

## Amendment 2 (2026-12-11, after the second failed gate; merged before the next run)
Run [48656860992](https://github.com/itsmarcusduong/vi-fakeguard/actions/runs/48656860992) stopped at
the Amendment 1 gate: the two deterministic re-runs of seed 13 gave dev macro-F1 0.4720 and 0.5043,
with different predictions. The log names the cause: PyTorch warned that the memory-efficient
attention backward pass has no deterministic implementation, and Amendment 1 only warned on such
ops. The gate did what it was for.

Finding kept for the report: with the same seed, data order and initial weights, two runs of the M3
configuration differed by 0.032 dev macro-F1. Differences between single runs of that size are
noise.

Changes, decided before the next run:
- Deterministic runs load the model with plain ("eager") attention.
- `torch.use_deterministic_algorithms(True)` without `warn_only`: any remaining non-deterministic op
  stops the run at once.
- Gate, comparisons and selection unchanged.
