"""Tables for the M4 report and README, from the per-row predictions in the results files.

Intervals: paired bootstrap over whole articles (2,000 resamples, seed 42), as in the protocol.
Usage: ``python scripts/report_m4.py`` prints the tables; tests check they appear verbatim.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from functools import cache
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vi_fakeguard.metrics import paired_group_bootstrap  # noqa: E402

LABELS = (0, 1, 2)
LABEL_NAMES = ("Supported", "Refuted", "NEI")
NAMES = {
    "B1": "B1 TF-IDF, claim",
    "B3e": "B3e XLM-R, claim (M3.1)",
    "E1": "E1 XLM-R, claim + gold evidence",
    "E2": "E2 XLM-R, claim + retrieved sentences",
}
COMPARISONS = (("E1", "B1"), ("E1", "B3e"), ("E2", "B1"), ("E2", "B3e"), ("E2", "E1"))


def load() -> tuple[dict, dict, dict]:
    read = lambda n: json.loads((ROOT / "results" / n).read_text(encoding="utf-8"))  # noqa: E731
    return read("m3_baselines.json"), read("m31_transformer_budget.json"), read("m4_evidence.json")


def systems(base: dict, m31: dict, m4: dict) -> dict[str, dict]:
    for split in ("dev", "test"):
        if not base["rows"][split]["id"] == m31["rows"][split]["id"] == m4["rows"][split]["id"]:
            raise ValueError(f"{split} rows differ between results files")
    out = {
        "B1": base["systems"]["B1_tfidf_claim"],
        "B3e": m31["seeds"][m31["representative_seed"]],
    }
    for key, name in (("E1", "E1_gold"), ("E2", "E2_retrieved")):
        variant = m4["variants"][name]
        out[key] = variant["seeds"][variant["representative_seed"]]
    return out


@cache
def _bootstrap(gold, a, b, groups) -> dict:
    return paired_group_bootstrap(gold, a, b, groups, LABELS, resamples=2000, seed=42)


def interval(base: dict, sys_: dict, a: str, b: str, split: str) -> dict:
    rows = base["rows"][split]
    return _bootstrap(
        tuple(rows["gold"]),
        tuple(sys_[a]["predictions"][split]),
        tuple(sys_[b]["predictions"][split]),
        tuple(rows["group"]),
    )


def _verdict(ci: dict) -> str:
    if ci["low"] > 0:
        return "better"
    return "worse" if ci["high"] < 0 else "tie"


def main_table(base: dict, m31: dict, m4: dict) -> str:
    s = systems(base, m31, m4)
    rows = [
        "| System | Dev macro-F1 | Test macro-F1 | Test F1 Supported / Refuted / NEI |",
        "|---|---|---|---|",
    ]
    for sid, name in NAMES.items():
        t = s[sid]["test"]
        per = " / ".join(f"{x:.3f}" for x in t["per_label_f1"])
        rows.append(f"| {name} | {s[sid]['dev']['macro_f1']:.3f} | {t['macro_f1']:.3f} | {per} |")
    return "\n".join(rows)


def comparison_table(base: dict, m31: dict, m4: dict) -> str:
    s = systems(base, m31, m4)
    rows = [
        "| Comparison | Split | Difference in macro-F1 | 95% interval | Result |",
        "|---|---|---|---|---|",
    ]
    for b, a in COMPARISONS:
        for split in ("dev", "test"):
            ci = interval(base, s, a, b, split)
            rows.append(
                f"| {b} - {a} | {split} | {ci['delta']:+.3f} | "
                f"[{ci['low']:+.3f}, {ci['high']:+.3f}] | {_verdict(ci)} |"
            )
    return "\n".join(rows)


def seed_table(m4: dict) -> str:
    rows = [
        "| Variant | Seed | Selected epoch (of 15) | Dev macro-F1 | Test macro-F1 |",
        "|---|---|---|---|---|",
    ]
    for name, variant in m4["variants"].items():
        for seed, r in variant["seeds"].items():
            epoch = next(h["epoch"] for h in r["history"] if h["selected"])
            mark = " (representative)" if seed == variant["representative_seed"] else ""
            rows.append(
                f"| {name} | {seed}{mark} | {epoch} | {r['dev']['macro_f1']:.3f} | "
                f"{r['test']['macro_f1']:.3f} |"
            )
        sm = variant["summary"]["test"]
        spread = f"{sm['mean']:.3f} [{sm['min']:.3f}, {sm['max']:.3f}]"
        rows.append(f"| {name} | mean [min, max] | | | {spread} |")
    return "\n".join(rows)


def retrieval_table(m4: dict) -> str:
    rows = [
        "| Split | Mean share of gold-evidence words retrieved | Rows with all words retrieved "
        "| Mean retrieved words |",
        "|---|---|---|---|",
    ]
    for split in ("train", "dev", "test"):
        st = m4["retrieval"]["stats"][split]
        rows.append(
            f"| {split} | {st['mean_gold_token_recall']:.3f} | {st['share_full_recall']:.1%} | "
            f"{st['mean_retrieved_words']:.1f} |"
        )
    return "\n".join(rows)


def gate_line(m4: dict) -> str:
    g = m4["reproduction_gate"]
    return (
        f"Reproduction gate: {'passed' if g['passed'] else 'FAILED'} (B3e seed {g['seed']} "
        f"re-trained: identical dev predictions, macro-F1 {g['rerun_dev_macro_f1']:.4f} = stored "
        f"{g['stored_dev_macro_f1']:.4f})."
    )


def decision(base: dict, m31: dict, m4: dict) -> dict[str, bool]:
    """Protocol rule: useful only if the test interval is above 0 against both B1 and B3e."""
    s = systems(base, m31, m4)
    return {
        e: all(interval(base, s, ref, e, "test")["low"] > 0 for ref in ("B1", "B3e"))
        for e in ("E1", "E2")
    }


def confusion_table(base: dict, m31: dict, m4: dict, sid: str) -> str:
    """Exploratory: dev confusion matrix of one system (rows gold, columns predicted)."""
    s = systems(base, m31, m4)
    gold = base["rows"]["dev"]["gold"]
    counts = Counter(zip(gold, s[sid]["predictions"]["dev"], strict=True))
    rows = [
        f"| {sid} dev: gold \\ predicted | " + " | ".join(LABEL_NAMES) + " |",
        "|---|---|---|---|",
    ]
    for g, name in zip(LABELS, LABEL_NAMES, strict=True):
        rows.append(f"| {name} | " + " | ".join(str(counts[(g, p)]) for p in LABELS) + " |")
    return "\n".join(rows)


def fixed_by_evidence(base: dict, m31: dict, m4: dict) -> str:
    """Exploratory: dev claims E1 gets right and B3e gets wrong, and the reverse, by gold label."""
    s = systems(base, m31, m4)
    gold = base["rows"]["dev"]["gold"]
    e1, b3 = s["E1"]["predictions"]["dev"], s["B3e"]["predictions"]["dev"]
    gain = Counter(g for g, a, b in zip(gold, e1, b3, strict=True) if a == g != b)
    loss = Counter(g for g, a, b in zip(gold, e1, b3, strict=True) if b == g != a)
    rows = ["| Dev gold label | E1 right, B3e wrong | B3e right, E1 wrong |", "|---|---|---|"]
    for g, name in zip(LABELS, LABEL_NAMES, strict=True):
        rows.append(f"| {name} | {gain[g]} | {loss[g]} |")
    return "\n".join(rows)


def tables(base: dict, m31: dict, m4: dict) -> list[str]:
    return [
        gate_line(m4),
        main_table(base, m31, m4),
        comparison_table(base, m31, m4),
        seed_table(m4),
        retrieval_table(m4),
        confusion_table(base, m31, m4, "E1"),
        confusion_table(base, m31, m4, "E2"),
        fixed_by_evidence(base, m31, m4),
    ]


def readme_tables(base: dict, m31: dict, m4: dict) -> list[str]:
    return [main_table(base, m31, m4)]


if __name__ == "__main__":
    loaded = load()
    for table in tables(*loaded):
        print(table, end="\n\n")
    print("useful:", decision(*loaded))
