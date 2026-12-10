# vi-fakeguard

Vietnamese **claim verification**: given a statement and a news article, is the statement
*supported*, *refuted*, or is there *not enough information*? The dataset is
[ViFactCheck](https://huggingface.co/datasets/tranthaihoa/vifactcheck) (AAAI 2025).

**Status:** v0.2.0 (data audit and article-disjoint split). Next: M3, baselines. **No model results exist yet.**

Claim verification is narrower than "fake news detection": the system checks a claim against a text
it is given. It does not decide on its own whether a piece of news is true.

## Results so far

**Data audit (M2, [report](docs/reports/v0.2.0.md)).** The published ViFactCheck splits were drawn per
claim, so test articles were also in train. This project uses an article-disjoint split
([ADR-0003](docs/decisions/ADR-0003-article-split.md)); numbers from the generator script
`scripts/report_m2.py`:

| | Published split | Article split (ADR-0003) |
|---|---|---|
| Articles (train / dev / test) | 1035 / 496 / 758 | 742 / 113 / 186 |
| Rows (train / dev / test) | 5062 / 723 / 1447 | 5058 / 726 / 1448 |
| Test articles also in train | 753 of 758 | 0 of 186 |
| Test rows from those articles | 1433 (99.0%) | 0 |
| Test statements with a near-duplicate in train (cosine >= 0.90) | 11 | 0 |

No model has been trained yet.

## What this project will measure

- How much a model can score from the claim alone, without reading any evidence.
- Evidence-based models against that baseline, with intervals that resample whole articles.

The milestones and their done criteria are in [PLAN.md](PLAN.md); data and metric rules are in
[docs/EVALUATION.md](docs/EVALUATION.md).

## Quick start

```bash
pip install -e ".[dev,audit]"
ruff check . && ruff format --check . && pytest
```

Data audit (downloads ViFactCheck from Hugging Face, writes `results/m2_audit.json`):

```bash
pip install -e ".[audit]"
python scripts/run_audit.py
```

Baselines (M3). The CPU baselines run on GitHub Actions (`results/m3_baselines` branch); the
transformer runs on a Kaggle T4 (`kaggle/m3_transformer` branch):

```bash
pip install -e ".[baselines]"
python scripts/run_baselines.py
pip install -e ".[transformer]"   # needs PyTorch and a GPU
python scripts/run_transformer.py
```

## Project layout

| Path | Contents |
|---|---|
| `src/vi_fakeguard/` | library code: metrics, data audit, article split loader, baselines, fine-tuning loop |
| `tests/` | unit tests and repository guards |
| `scripts/` | experiment runners (`run_*.py`), release helpers, Kaggle bridge |
| `docs/decisions/` | decision records |
| `docs/protocols/` | experiment protocols, merged before a run |
| `docs/reports/` | one report per release |
| `.github/workflows/` | `ci`, `eval` (CPU runs on `results/**` branches), `release`, `kaggle`, `kaggle-collect` |

## Data and licence

Code: MIT. The dataset is downloaded at run time and is not stored in this repository. Its Hugging
Face card states MIT; the claims are built on articles from Vietnamese news outlets, whose own
rights are not covered by that statement.
