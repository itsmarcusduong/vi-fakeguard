"""Tables for the model card and the v1.0.0 report, from the results files (never typed by hand).

Usage: ``python scripts/report_m5.py`` prints the tables; tests check they appear verbatim.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import report_m4  # noqa: E402


def load() -> tuple[dict, dict]:
    read = lambda n: json.loads((ROOT / "results" / n).read_text(encoding="utf-8"))  # noqa: E731
    return read("m5_export.json"), read("m5_demo_smoke.json")


def performance_table() -> str:
    """E2 next to the references, from the M4 per-row predictions (test, article split)."""
    base, m31, m4 = report_m4.load()
    s = report_m4.systems(base, m31, m4)
    rows = [
        "| System | Test macro-F1 | Test F1 Supported / Refuted / NEI |",
        "|---|---|---|",
    ]
    for sid in ("B1", "B3e", "E2", "E1"):
        t = s[sid]["test"]
        per = " / ".join(f"{x:.3f}" for x in t["per_label_f1"])
        rows.append(f"| {report_m4.NAMES[sid]} | {t['macro_f1']:.3f} | {per} |")
    return "\n".join(rows)


def gate_table(export: dict, smoke: dict) -> str:
    rows = ["| Check | Result |", "|---|---|"]
    retrain, reload = export["retrain_gate"]["passed"], export["reload_gate"]["passed"]
    rows.append(f"| Re-trained E2 seed 42 gives the M4 dev predictions | {retrain} |")
    rows.append(f"| Saved files reloaded on GPU give the same predictions | {reload} |")
    rows.append(f"| Rebuilt retriever selects the same sentences | {export['retrieval_parity']} |")
    cpu = export["cpu_gate"]
    rows.append(
        f"| CPU path on Kaggle: agreement / macro-F1 difference | {cpu['agreement']:.4f} / "
        f"{cpu['macro_f1_difference']:.4f} |"
    )
    sc = smoke["cpu_gate"]
    rows.append(
        f"| Published files on a clean GitHub runner: agreement / macro-F1 difference | "
        f"{sc['agreement']:.4f} / {sc['macro_f1_difference']:.4f} |"
    )
    rows.append(
        f"| CPU time per claim on that runner (seconds) | {smoke['cpu_seconds_per_claim']:.3f} |"
    )
    rows.append(
        f"| Streamlit app starts and answers its health check | {smoke['streamlit_health']} |"
    )
    return "\n".join(rows)


def files_table(export: dict) -> str:
    rows = ["| File | Bytes | SHA-256 (first 16) |", "|---|---|---|"]
    for name, info in export["files"].items():
        rows.append(f"| {name} | {info['bytes']:,} | `{info['sha256'][:16]}` |")
    return "\n".join(rows)


def tables(export: dict, smoke: dict) -> list[str]:
    return [performance_table(), gate_table(export, smoke), files_table(export)]


if __name__ == "__main__":
    for table in tables(*load()):
        print(table, end="\n\n")
