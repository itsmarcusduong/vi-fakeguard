# Plan

Milestones and done criteria, written before the work they describe. Criteria are not changed after
results are seen; a new criterion goes into a new milestone. Status is updated only with a link to
evidence.

| Milestone | Release | Done when | Status |
|---|---|---|---|
| M1 Scaffold | v0.1.0 | CI green on `main`; metrics and the article-grouped bootstrap tested against hand-computed values | Done - #1, #2, [report](docs/reports/v0.1.0.md) |
| M2 Data audit | v0.2.0 | from a real run in `results/`: row and label counts per split; exact and near-duplicate statements; articles shared between splits; pinned dataset revision. If any article is shared, an article-grouped split is defined by ADR before any model is trained | Done - #4, `results/m2_audit.json`, `results/m2_split.json`, ADR-0003 (article split) |
| M3 Baselines | v0.3.0 | protocol merged first; majority class, claim-only TF-IDF, claim+evidence TF-IDF and a claim-only transformer compared on dev; selected systems run once on test with article-level intervals | Done - #8, `results/m3_baselines.json`, `results/m3_transformer.json`; M4 reference: B1 |
| M3.1 Transformer budget (optional) | v0.3.1 | new protocol: B3 with a larger training budget, chosen on dev, because every seed stopped at the last epoch | Done - #12, `results/m31_transformer_budget.json`; gate passed on the fourth attempt (three amendments); M4 reference by rule: B1 |
| M4 Evidence models | v0.4.0 | protocol merged first; a transformer with gold evidence (E1) and with evidence retrieved from the article (E2), each against B1 and B3e; one factor changed per variant; error analysis; decision rule applied once on test | Done - #19, `results/m4_evidence.json`; E1 and E2 useful; E2 served in M5 (ADR-0005) |
| M5 Demo + model card | v1.0.0 | E2 re-trained and exported with parity gates (protocol `docs/protocols/m5_export.md`) and published as a GitHub Release asset; Streamlit demo runs from a clean clone with the published files; model card states intended use and limits; README quick start verified | Done - #23, `results/m5_export.json`, `results/m5_demo_smoke.json`, [model card](docs/MODEL_CARD.md) |
| M6 Explanations | v1.1.0 | protocol merged first (`docs/protocols/m6_explanations.md`); demo path reproduces stored E2 dev predictions; sentence occlusion and mismatch hints measured on dev against the annotated evidence, shown only as the protocol's rules decide; test scored once; demo, model card and README updated | Done - #28, `results/m6_explanations.json`, [report](docs/reports/v1.1.0.md); key sentence, both hints and a 0.90 warning shown |

Out of scope: image or multimodal input, data collection or crawling, and judging news without a
reference article (see ADR-0001).
