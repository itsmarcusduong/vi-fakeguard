# Protocol M4: does reading the evidence help?

Merged before any run (issue #19). Amendments are appended with a date.

## Question
M3 and M3.1 showed that the claim alone predicts much of the label (B1 TF-IDF 0.456, B3e XLM-R
0.503 mean test macro-F1). Does a model that reads the claim together with evidence do better, and
does that still hold when the evidence is retrieved from the article instead of written by annotators?

## Data
Article split of ADR-0003 at revision `2df6236`, rebuilt and checked against `results/m2_split.json`.

## Systems (each variant changes one factor)
| Id | Input | Changes from |
|---|---|---|
| B3e (M3.1) | claim | reference |
| E1 | claim + gold evidence (`Evidence` column) | B3e: adds gold evidence |
| E2 | claim + the 2 article sentences most similar to the claim | E1: evidence retrieved instead of gold |

Retrieval for E2: the context is split into sentences; TF-IDF word 1-2-grams (min_df 2, sublinear
tf) are fitted on train contexts only; the 2 sentences with the highest cosine similarity to the
claim are joined in article order. No gold evidence is used. Diagnostic only: share of gold-evidence
word types found in the retrieved text.

Training, as B3e: `FacebookAI/xlm-roberta-base` at the revision M3.1 used, 15 epochs, lr 2e-5,
batch 32, linear schedule with 10% warmup, weight decay 0.01, deterministic kernels, plain
attention, seed set before the model is built, seeds 13, 42, 87, epoch chosen per seed on dev.
One difference: maximum length 256 tokens for the pair (claims alone fit in 128); only the
evidence is truncated.

## Reproduction gate
Before E1 and E2, seed 13 of B3e is retrained with the M3.1 configuration and must give exactly the
dev predictions stored in `results/m31_transformer_budget.json`. If not, the run stops (FAILED) and
the library versions of both runs are compared in the report; the gate is not loosened.

## Selection, test and comparisons
- Epoch per seed on dev; test predicted once per seed. Each variant is represented by its
  median-dev seed; mean, min and max over seeds are reported.
- Paired bootstrap over articles, 2,000 resamples, 95% interval; an interval containing 0 is a tie.

| Comparison | Answers |
|---|---|
| E1 - B1, E1 - B3e (test) | does gold evidence help beyond the claim? |
| E2 - B1, E2 - B3e (test) | does retrieved evidence help beyond the claim? |
| E2 - E1 (test) | cost of retrieving instead of being given the evidence |

## Decision rule
An evidence model counts as useful only if its test interval is above 0 against **both** B1 (the
M4 reference under the M3 and M3.1 rules) and B3e (stricter condition agreed with the repository
owner on 2026-12-15, before any M4 run). The system M5 serves is E2 if it is useful; if only E1 is
useful, the report says that the gain depends on annotator evidence and M5 is discussed again; if
neither is, the project's conclusion is that the dataset mainly measures cues in the claims.

## Error analysis (after the decision, labelled exploratory)
Per-label F1 and confusion matrices on dev for E1 and E2; dev claims where E1 is right and B3e
wrong, counted by label.

## Constraints and invalid run
One Kaggle T4 job (`m4_evidence`), about 2.5 hours; the results file is written after the gate and
after each variant, so a stopped run leaves its finished part. Invalid: gate failure, split or
revision mismatch, a variant with fewer than three seeds, missing per-row predictions.

## Known limits
- Gold evidence is written by annotators and may restate the claim closely, which favours E1.
- Lexical retrieval misses paraphrased evidence.
- Dev has 113 articles; test 186.
