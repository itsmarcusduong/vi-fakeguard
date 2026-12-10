# ADR-0003: Split ViFactCheck again by article

Date: 2026-12-11. Status: Accepted (repository owner chose this option after the M2 stop rule fired).

## Context
The M2 audit (`results/m2_audit.json`, run 48642653673, dataset revision `2df6236`) found that the
published splits were drawn per claim, not per article: 753 of the 758 test articles and 495 of the
496 dev articles also appear in train (99% of test rows). Refuted claims are edited versions of
supported claims from the same article, so a model can be scored on articles whose other claims it
saw with labels during training.

The protocol's own fix (drop train and dev rows that share an article with a later split) would
remove 85% of train and 74% of dev, above its 20% limit, so the run stopped for a decision.

## Decision
- Pool the three published splits (7,232 rows) and assign whole articles to test, dev and train.
- Article key: normalized URL (every row has one; each URL maps to exactly one context).
- Order articles by `sha256("vifactcheck-article-split-v1:" + key)`; test takes articles until it
  holds at least 20% of rows, then dev until 10%, the rest is train. No stratification by label;
  label counts per split are reported.
- The row ids of each split are written to `results/m2_split.json` by the same Actions run that
  re-runs the audit, so the split is checkable without storing dataset text.
- The dataset is pinned to revision `2df623632299a3459ad95feeff9ac67d7205a42a`.
- Main results use this split. The published split may be reported once, labelled as sharing
  articles between train and test, only for comparison with the paper.

## Alternatives
- Keep the published split: comparable with the paper, but measures memorised articles.
- Drop overlapping rows (protocol rule): about 760 train rows would remain.
- Stratify articles by label mix: more balanced labels, but a more complex rule with little gain at
  roughly 1,000 articles; rejected for simplicity.

## Consequences
- Numbers are not directly comparable with the paper.
- Test holds fewer independent articles than rows, so intervals resample articles (already the rule).
- Statements that are near-duplicates across different articles remain; they are counted again on
  the new split.
