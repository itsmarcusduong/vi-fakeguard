"""Tables for the M3.1 report and README, from the per-row predictions in the results files.

Intervals: paired bootstrap over whole articles (2,000 resamples, seed 42), as in the protocol.
Usage: ``python scripts/report_m31.py`` prints the tables; tests check they appear verbatim.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vi_fakeguard.metrics import paired_group_bootstrap  # noqa: E402

LABELS = (0, 1, 2)


def load() -> tuple[dict, dict, dict]:
    read = lambda n: json.loads((ROOT / "results" / n).read_text(encoding="utf-8"))  # noqa: E731
    return (
        read("m3_baselines.json"),
        read("m3_transformer.json"),
        read("m31_transformer_budget.json"),
    )


def predictions(base: dict, m3: dict, m31: dict) -> dict[str, dict]:
    for split in ("dev", "test"):
        if not base["rows"][split]["id"] == m3["rows"][split]["id"] == m31["rows"][split]["id"]:
            raise ValueError(f"{split} rows differ between results files")
    return {
        "B1": base["systems"]["B1_tfidf_claim"]["predictions"],
        "B3": m3["seeds"][m3["representative_seed"]]["predictions"],
        "B3e": m31["seeds"][m31["representative_seed"]]["predictions"],
    }


def interval(base: dict, preds: dict, a: str, b: str, split: str) -> dict:
    rows = base["rows"][split]
    return paired_group_bootstrap(
        rows["gold"], preds[a][split], preds[b][split], rows["group"], LABELS, 2000, 42
    )


def _verdict(ci: dict) -> str:
    if ci["low"] > 0:
        return "better"
    return "worse" if ci["high"] < 0 else "tie"


def seed_table(m31: dict) -> str:
    rows = [
        "| Seed | Selected epoch (of 15) | Dev macro-F1 | Test macro-F1 | Final train loss |",
        "|---|---|---|---|---|",
    ]
    for seed, r in m31["seeds"].items():
        epoch = next(h["epoch"] for h in r["history"] if h["selected"])
        mark = " (representative)" if seed == m31["representative_seed"] else ""
        rows.append(
            f"| {seed}{mark} | {epoch} | {r['dev']['macro_f1']:.3f} | {r['test']['macro_f1']:.3f} "
            f"| {r['history'][-1]['train_loss']:.3f} |"
        )
    sm = m31["summary"]["test"]
    rows.append(f"| mean [min, max] | | | {sm['mean']:.3f} [{sm['min']:.3f}, {sm['max']:.3f}] | |")
    return "\n".join(rows)


def comparison_table(base: dict, m3: dict, m31: dict) -> str:
    preds = predictions(base, m3, m31)
    rows = [
        "| Comparison | Split | Difference in macro-F1 | 95% interval | Result |",
        "|---|---|---|---|---|",
    ]
    for b, a in (("B3e", "B1"), ("B3e", "B3")):
        for split in ("dev", "test"):
            ci = interval(base, preds, a, b, split)
            rows.append(
                f"| {b} - {a} | {split} | {ci['delta']:+.3f} | "
                f"[{ci['low']:+.3f}, {ci['high']:+.3f}] | {_verdict(ci)} |"
            )
    return "\n".join(rows)


def gate_line(m31: dict) -> str:
    g = m31["reproduction_gate"]
    a, b = g["rerun_dev_macro_f1"]
    return (
        f"Reproduction gate: {'passed' if g['passed'] else 'FAILED'} (two deterministic re-runs of "
        f"seed {g['seed']} with the M3 configuration: dev macro-F1 {a:.4f} and {b:.4f}; "
        f"M3 reported {g['m3_dev_macro_f1']:.4f})."
    )


def m4_reference(base: dict, m3: dict, m31: dict) -> str:
    """Protocol rule: B3e if its dev interval against B1 is above 0, else B1."""
    ci = interval(base, predictions(base, m3, m31), "B1", "B3e", "dev")
    return "B3e" if ci["low"] > 0 else "B1"


def tables(base: dict, m3: dict, m31: dict) -> list[str]:
    return [gate_line(m31), seed_table(m31), comparison_table(base, m3, m31)]


def readme_tables(base: dict, m3: dict, m31: dict) -> list[str]:
    return [comparison_table(base, m3, m31)]


if __name__ == "__main__":
    loaded = load()
    for table in tables(*loaded):
        print(table, end="\n\n")
    print("M4 reference:", m4_reference(*loaded))
