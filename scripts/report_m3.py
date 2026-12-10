"""Tables for the M3 report and README, computed from the per-row predictions in the results files.

Intervals: paired bootstrap over whole articles (2,000 resamples, seed 42), as in the protocol.
Usage: ``python scripts/report_m3.py`` prints the tables; tests check they appear verbatim.
"""

from __future__ import annotations

import json
import sys
from functools import cache
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vi_fakeguard.metrics import paired_group_bootstrap  # noqa: E402

LABELS = (0, 1, 2)
NAMES = {
    "B0": "B0 majority class",
    "B1": "B1 TF-IDF, claim",
    "B2": "B2 TF-IDF, claim + gold evidence",
    "B3": "B3 XLM-R base, claim",
}
COMPARISONS = (("B1", "B0"), ("B2", "B1"), ("B3", "B1"))


def load() -> tuple[dict, dict]:
    read = lambda n: json.loads((ROOT / "results" / n).read_text(encoding="utf-8"))  # noqa: E731
    return read("m3_baselines.json"), read("m3_transformer.json")


def systems(base: dict, trans: dict) -> dict[str, dict]:
    """Predictions and scores per system id; B3 is the representative (median-dev) seed."""
    for split in ("dev", "test"):
        if base["rows"][split]["id"] != trans["rows"][split]["id"]:
            raise ValueError(f"{split} rows differ between the two results files")
    seed = trans["seeds"][trans["representative_seed"]]
    out = {sid[:2]: s for sid, s in base["systems"].items()}
    out["B3"] = seed
    return out


def _interval(base: dict, sys_: dict, a: str, b: str, split: str) -> dict:
    rows = base["rows"][split]
    return _bootstrap(
        tuple(rows["gold"]),
        tuple(sys_[a]["predictions"][split]),
        tuple(sys_[b]["predictions"][split]),
        tuple(rows["group"]),
    )


@cache
def _bootstrap(gold, pred_a, pred_b, groups) -> dict:
    return paired_group_bootstrap(gold, pred_a, pred_b, groups, LABELS, resamples=2000, seed=42)


def _verdict(ci: dict) -> str:
    if ci["low"] > 0:
        return "better"
    if ci["high"] < 0:
        return "worse"
    return "tie"


def main_table(base: dict, trans: dict) -> str:
    s = systems(base, trans)
    rows = [
        "| System | Dev macro-F1 | Test macro-F1 | Test accuracy "
        "| Test F1 Supported / Refuted / NEI |",
        "|---|---|---|---|---|",
    ]
    for sid, name in NAMES.items():
        t = s[sid]["test"]
        per = " / ".join(f"{x:.3f}" for x in t["per_label_f1"])
        rows.append(
            f"| {name} | {s[sid]['dev']['macro_f1']:.3f} | {t['macro_f1']:.3f} | "
            f"{t['accuracy']:.3f} | {per} |"
        )
    return "\n".join(rows)


def comparison_table(base: dict, trans: dict) -> str:
    s = systems(base, trans)
    rows = [
        "| Comparison | Split | Difference in macro-F1 | 95% interval | Result |",
        "|---|---|---|---|---|",
    ]
    for b, a in COMPARISONS:
        for split in ("dev", "test"):
            ci = _interval(base, s, a, b, split)
            rows.append(
                f"| {b} - {a} | {split} | {ci['delta']:+.3f} | "
                f"[{ci['low']:+.3f}, {ci['high']:+.3f}] | {_verdict(ci)} |"
            )
    return "\n".join(rows)


def seed_table(trans: dict) -> str:
    rows = ["| Seed | Selected epoch | Dev macro-F1 | Test macro-F1 |", "|---|---|---|---|"]
    for seed, r in trans["seeds"].items():
        epoch = next(h["epoch"] for h in r["history"] if h["selected"])
        mark = " (representative)" if seed == trans["representative_seed"] else ""
        rows.append(
            f"| {seed}{mark} | {epoch} | {r['dev']['macro_f1']:.3f} | {r['test']['macro_f1']:.3f} |"
        )
    sm = trans["summary"]["test"]
    rows.append(f"| mean [min, max] | | | {sm['mean']:.3f} [{sm['min']:.3f}, {sm['max']:.3f}] |")
    return "\n".join(rows)


def grid_table(base: dict) -> str:
    rows = ["| C | B1 dev macro-F1 | B2 dev macro-F1 |", "|---|---|---|"]
    b1 = base["systems"]["B1_tfidf_claim"]
    b2 = base["systems"]["B2_tfidf_claim_evidence"]
    for g1, g2 in zip(b1["dev_grid"], b2["dev_grid"], strict=True):
        mark1 = " (selected)" if g1["c"] == b1["selected"]["c"] else ""
        mark2 = " (selected)" if g2["c"] == b2["selected"]["c"] else ""
        rows.append(
            f"| {g1['c']:g} | {g1['dev_macro_f1']:.3f}{mark1} | {g2['dev_macro_f1']:.3f}{mark2} |"
        )
    return "\n".join(rows)


def m4_reference(base: dict, trans: dict) -> str:
    """Protocol rule: higher dev macro-F1 of B1 and B3; a dev tie goes to B1."""
    s = systems(base, trans)
    ci = _interval(base, s, "B1", "B3", "dev")
    if _verdict(ci) == "tie":
        return "B1"
    return "B3" if ci["delta"] > 0 else "B1"


def tables(base: dict, trans: dict) -> list[str]:
    return [
        main_table(base, trans),
        comparison_table(base, trans),
        seed_table(trans),
        grid_table(base),
    ]


def readme_tables(base: dict, trans: dict) -> list[str]:
    return [main_table(base, trans)]


if __name__ == "__main__":
    b, t = load()
    for table in tables(b, t):
        print(table, end="\n\n")
    print("M4 reference:", m4_reference(b, t))
