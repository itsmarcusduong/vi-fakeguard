# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/). Versions follow [PLAN.md](PLAN.md).

## [Unreleased]

## [1.1.0] - 2026-12-16

### Added
- M6 protocol `docs/protocols/m6_explanations.md`: sentence occlusion and mismatch hints for the demo, each measured on dev against the annotated evidence before it is shown (#28).
- `vi_fakeguard.explain` (sentence occlusion, mismatch hints, warning threshold), `Verifier.explain`, per-sentence retrieval, article-grouped bootstrap of a mean and of a rate difference, `scripts/run_explanations.py` (eval job `m6_explanations`, eval timeout 90 min) (#28).
- M6 results `results/m6_explanations.json` (eval run 49619116800): gate passed; key sentence agrees with the annotated evidence on 0.713 of informative test claims; both hint types and a warning below 0.90 shown; `scripts/report_m6.py` and README section (#28).

### Changed
- Demo shows the key sentence with its probability drop, number and name hints and a low-confidence warning below 0.90, as decided in M6 (`vi_fakeguard.explain.DEMO`, checked against the results file); model card section on explanations; README demo commands use a virtual environment and `python -m` (#28).

## [1.0.0] - 2026-12-16

### Added
- M5 export: `vi_fakeguard.predict` (E2 inference, checksum-verified model download), retriever serialisation, `scripts/run_export.py` (Kaggle job `m5_export`, four parity gates), `publish-model` workflow (GitHub pre-release assets).
- Streamlit demo (`app/streamlit_app.py`), clean-machine smoke check (`scripts/run_demo_smoke.py`, eval job `m5_demo_smoke`), model card (`docs/MODEL_CARD.md`) and its table generator (`scripts/report_m5.py`).
- E2 model files published as the GitHub pre-release `e2-model-v1`.

## [0.4.0] - 2026-12-15

### Added
- M4: claim + evidence pairs for the fine-tuning loop, in-article sentence retrieval, `scripts/run_evidence.py` (Kaggle job `m4_evidence`).
- M4 results and report generator `scripts/report_m4.py`; ADR-0005 (E2 is the served system).

### Found
- Evidence helps far beyond the claim: test macro-F1 0.818 with gold evidence (E1) and 0.693 with two retrieved article sentences (E2), against 0.516 for the claim-only XLM-R.

## [0.3.1] - 2026-12-15

### Added
- M3.1: claim-only XLM-R with 15 epochs and a reproduction gate (`scripts/run_transformer_budget.py`); Amendment 1: deterministic GPU kernels and a two-run gate after the first gate failed. Amendment 2: plain attention and strict determinism after the second gate failed. Amendment 3: seed set before the model is built (the classification head was initialised outside the seed).
- M3.1 report generator `scripts/report_m31.py`.

### Found
- With 15 epochs a claim-only XLM-R beats the claim-only TF-IDF on test (+0.060 macro-F1, [+0.030, +0.092]); on dev the difference is a tie.

### Fixed
- The transformer runner built the model before setting the seed, so the classification head ignored the seed (M3 B3 numbers are not reproducible by seed; correction note in the v0.3.0 report).

## [0.3.0] - 2026-12-11

### Added
- M3 baselines: article-split loader with reproduction gate, majority / TF-IDF baselines, claim-only transformer fine-tuning (`scripts/run_baselines.py`, `scripts/run_transformer.py`).
- M3 results and report generator `scripts/report_m3.py` (intervals from per-row predictions).

### Found
- A claim-only TF-IDF model scores 0.456 test macro-F1 (majority class 0.172); gold evidence and a claim-only XLM-R tie with it.

## [0.2.0] - 2026-12-11

### Added
- M2 data audit: article overlap, duplicate statements, evidence check, label cues (`scripts/run_audit.py`).
- Article-disjoint re-split of ViFactCheck (ADR-0003), row ids in `results/m2_split.json`; dataset pinned to revision `2df6236`.

### Found
- The published splits share articles: 99% of test rows come from articles also in train (`results/m2_audit.json`).

### Fixed
- `eval` workflow did not start on a new `results/**` branch (path filter removed).

## [0.1.0] - 2026-12-11

### Added
- Repository scaffold: plan, decision records, CI, release and Kaggle workflows.
- Accuracy, macro-F1 and an article-grouped paired bootstrap, with hand-computed tests.
