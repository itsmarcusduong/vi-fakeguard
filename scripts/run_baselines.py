"""M3 CPU baselines on the article split (protocol: docs/protocols/m3_baselines.md).

B0 majority class, B1 TF-IDF on the claim, B2 TF-IDF on claim and gold evidence. The regularisation
strength C is chosen on dev from a fixed grid; test is predicted once, with the chosen C.
Writes ``results/m3_baselines.json`` with per-row predictions so every number can be recomputed.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from _common import LABELS, provenance, rows_block, scores  # noqa: E402

from vi_fakeguard.baselines import majority_label, tfidf_logreg  # noqa: E402
from vi_fakeguard.data import DATASET, REVISION  # noqa: E402
from vi_fakeguard.metrics import macro_f1  # noqa: E402

OUT = Path("results/m3_baselines.json")
GRID = (0.1, 0.3, 1.0, 3.0, 10.0)
TFIDF_SYSTEMS = {
    "B1_tfidf_claim": ("Statement",),
    "B2_tfidf_claim_evidence": ("Statement", "Evidence"),
}


def select(grid: list[dict]) -> dict:
    """Highest dev macro-F1; on an exact tie the smaller C (stronger regularisation)."""
    return max(grid, key=lambda g: (g["dev_macro_f1"], -g["c"]))


def run(split: dict) -> dict:
    train, dev, test = split["train"], split["dev"], split["test"]
    y_train = [int(y) for y in train["labels"]]
    systems = {}
    majority = majority_label(y_train)
    systems["B0_majority"] = {
        "selected": {"label": majority},
        "dev_grid": [],
        "predictions": {"dev": [majority] * len(dev["id"]), "test": [majority] * len(test["id"])},
    }
    for name, fields in TFIDF_SYSTEMS.items():
        grid = []
        for c in GRID:
            pred = tfidf_logreg(
                [train[f] for f in fields], y_train, {"dev": [dev[f] for f in fields]}, c
            )["dev"]
            grid.append({"c": c, "dev_macro_f1": round(macro_f1(dev["labels"], pred, LABELS), 4)})
        best = select(grid)
        start = time.perf_counter()
        pred = tfidf_logreg(
            [train[f] for f in fields],
            y_train,
            {"dev": [dev[f] for f in fields], "test": [test[f] for f in fields]},
            best["c"],
        )
        systems[name] = {
            "fields": list(fields),
            "selected": {"c": best["c"]},
            "dev_grid": grid,
            "seconds_fit_and_predict": round(time.perf_counter() - start, 2),
            "predictions": pred,
        }
    for system in systems.values():
        system["dev"] = scores(dev["labels"], system["predictions"]["dev"])
        system["test"] = scores(test["labels"], system["predictions"]["test"])
    return {"rows": {"dev": rows_block(dev), "test": rows_block(test)}, "systems": systems}


def main() -> None:  # pragma: no cover - needs network
    from vi_fakeguard.data import load_article_split

    split = load_article_split()  # reproduction gate: raises if the split differs from M2
    result = {
        "experiment": "m3_baselines",
        "protocol": "docs/protocols/m3_baselines.md",
        "dataset": {"name": DATASET, "revision": REVISION, "split": "results/m2_split.json"},
        **provenance(),
        "gate": {s: len(split[s]["id"]) for s in ("train", "dev", "test")},
        **run(split),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    for name, s in result["systems"].items():
        print(name, s["selected"], "dev", s["dev"]["macro_f1"], "test", s["test"]["macro_f1"])


if __name__ == "__main__":
    sys.exit(main())
