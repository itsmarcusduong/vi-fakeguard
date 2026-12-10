# vi-fakeguard

Vietnamese **claim verification**: given a statement and a news article, is the statement
*supported*, *refuted*, or is there *not enough information*? The dataset is
[ViFactCheck](https://huggingface.co/datasets/tranthaihoa/vifactcheck) (AAAI 2025).

**Status:** v0.1.0 (scaffold). Next: M2, data audit. **No model results exist yet.**

Claim verification is narrower than "fake news detection": the system checks a claim against a text
it is given. It does not decide on its own whether a piece of news is true.

## What this project will measure

- Leakage first: whether claims from one article appear in more than one split.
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

## Project layout

| Path | Contents |
|---|---|
| `src/vi_fakeguard/` | library code: metrics, data audit checks |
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
