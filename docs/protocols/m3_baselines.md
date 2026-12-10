# Protocol M3: baselines on the article split

Merged before any run (issue #8). Amendments are appended with a date.

## Questions
1. How much can a model score from the claim alone, without the article? (claim-only cue)
2. Does adding the gold evidence help a lexical model?
3. How strong is a pretrained transformer that reads the claim alone? This is the bar every
   evidence model in M4 must clear.

## Data
ViFactCheck at revision `2df6236`, article-disjoint split of ADR-0003 (`results/m2_split.json`).
Every runner rebuilds the split and stops unless rows, labels and ids match the file exactly
(reproduction gate; there are no model numbers from an earlier milestone to reproduce).
Gold evidence is the `Evidence` column written by the annotators: an oracle input, not a retrieved one.

## Systems (each variant changes one thing)
| Id | Input | Model | Choice made on dev |
|---|---|---|---|
| B0 | none | majority label of train | none |
| B1 | claim | TF-IDF word 1-2-grams (min_df 2, sublinear tf) + logistic regression | C in {0.1, 0.3, 1, 3, 10} |
| B2 | claim + gold evidence (separate vocabularies) | same as B1 | C in the same grid |
| B3 | claim | `FacebookAI/xlm-roberta-base` fine-tuned, seeds 13, 42, 87 | epoch (1-4) per seed |

B3 settings, fixed: lr 2e-5, batch 32, max length 128, linear schedule with 10% warmup, weight decay
0.01, AdamW, gradient clipping 1.0, mixed precision on GPU, one Kaggle T4. The model revision is
resolved at run time and recorded.

Why XLM-R rather than PhoBERT for B3 (ADR-0004): PhoBERT's card states AGPL-3.0 and requires input segmented
with VnCoreNLP (a Java tool) to match its pre-training; XLM-R base is MIT and needs no segmenter.
PhoBERT can be added in M4 as a separate, single-factor comparison.

## Selection and test
- Within a system, the configuration with the highest dev macro-F1 is selected; on an exact tie the
  smaller C (B1, B2) or the earlier epoch (B3).
- Test is predicted once per system, for its selected configuration. No system is chosen by test.
- B3 is represented in paired comparisons by the seed whose dev macro-F1 is the median of the three;
  mean, min and max over seeds are reported as well.

## Metrics and comparisons
Macro-F1 (primary), accuracy, per-label F1. Paired bootstrap resampling whole articles, 2,000
resamples, 95% interval; an interval containing 0 is a tie. Computed by `scripts/report_m3.py` from
the per-row predictions stored in the results files.

| Comparison | Answers |
|---|---|
| B1 - B0 on test | question 1: a claim-only cue exists if the interval is above 0 |
| B2 - B1 on test | question 2 |
| B3 - B1 on test | question 3 |

## Decision rule for M4
The claim-only reference for M4 is whichever of B1 and B3 has the higher dev macro-F1; if their dev
difference is a tie, B1 (simpler). An M4 evidence model counts as useful only if its interval
against that reference on test is above 0.

## Constraints
B0-B2: one GitHub Actions run, under 30 minutes. B3: one Kaggle T4 run, under 1 hour.

## Invalid run
Gate failure, dataset or split revision mismatch, a run that does not report every grid point and
seed, or a results file without per-row predictions.

## Known limits
- Dev has 113 articles and test 186; intervals will be wide and dev selection noisy.
- Gold evidence overstates what a real system has; M4 measures retrieved evidence.
- Three seeds give a rough spread, not a stable estimate of seed variance.
