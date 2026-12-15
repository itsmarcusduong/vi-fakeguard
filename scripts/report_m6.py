"""Tables for the M6 explanations (README, model card, v1.1.0 report), from the results file.

Usage: ``python scripts/report_m6.py`` prints the tables; tests check they appear verbatim.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).parents[1]
HINT_NAMES = {"numbers": "Number not found", "names": "Name not found"}


def load() -> dict:
    return json.loads((ROOT / "results" / "m6_explanations.json").read_text(encoding="utf-8"))


def _ci(block: dict, key: str = "value") -> str:
    return f"{block[key]:.3f} [{block['low']:.3f}, {block['high']:.3f}]"


def _signed(block: dict) -> str:
    return f"{block['delta']:+.3f} [{block['low']:+.3f}, {block['high']:+.3f}]"


def occlusion_table(r: dict) -> str:
    dev, test = r["dev"]["occlusion"], r["test"]
    rows = [
        "| Sentence chosen | Split | Claims | Agrees with annotated evidence (95% interval) |",
        "|---|---|---|---|",
        f"| Key sentence (occlusion) | dev | {dev['claims_informative']} | "
        f"{_ci(dev['key_sentence']['agreement'])} |",
        f"| Key sentence (occlusion) | test | {test['claims_informative']} | "
        f"{_ci(test['key_sentence']['agreement'])} |",
        f"| Retriever's top sentence (reference) | dev | {dev['claims_informative']} | "
        f"{_ci(dev['tfidf_top1_reference']['agreement'])} |",
        "| Chance | - | - | 0.500 |",
    ]
    return "\n".join(rows)


def hint_table(r: dict) -> str:
    rows = [
        "| Hint | Split | Claims flagged | Not Supported if flagged / not flagged | "
        "Difference (95% interval) |",
        "|---|---|---|---|---|",
    ]
    for kind, name in HINT_NAMES.items():
        for split in ("dev", "test"):
            block = (r["dev"]["hints"] if split == "dev" else r["test"]["hints"]).get(kind)
            if block is None:
                continue
            rows.append(
                f"| {name} | {split} | {block['claims_flagged']} | "
                f"{block['share_not_supported_flagged']:.3f} / "
                f"{block['share_not_supported_unflagged']:.3f} | "
                f"{_signed(block['not_supported_difference'])} |"
            )
    return "\n".join(rows)


def warning_table(r: dict) -> str:
    rows = [
        "| Split | Threshold | Share warned | Accuracy warned / not warned |",
        "|---|---|---|---|",
    ]
    for split in ("dev", "test"):
        w = r[split]["warning"]
        if w is None:
            rows.append(f"| {split} | none | - | - |")
            continue
        rows.append(
            f"| {split} | {w['threshold']:.2f} | {w['share_warned']:.3f} | "
            f"{w['accuracy_warned']:.3f} / {w['accuracy_not_warned']:.3f} |"
        )
    return "\n".join(rows)


def check_table(r: dict) -> str:
    gate, speed, occ, dec = r["gate"], r["speed"], r["dev"]["occlusion"], r["decisions"]
    rows = [
        "| Check or decision | Value |",
        "|---|---|",
        f"| Demo path vs stored E2 dev predictions: agreement / macro-F1 difference | "
        f"{gate['cpu']['agreement']:.4f} / {gate['cpu']['macro_f1_difference']:.4f} |",
        f"| Per-sentence retrieval equals the demo's evidence | {gate['retrieval_parity']} |",
        f"| Seconds per claim, verify + occlusion, single claims on the runner | "
        f"{speed['seconds_per_claim_single']:.3f} |",
        f"| Dev: label flips when the key / the other sentence is removed | "
        f"{occ['flip_rate']['remove_key']:.3f} / {occ['flip_rate']['remove_other']:.3f} |",
        f"| Decision: occlusion wording | {dec['occlusion_wording']} |",
        f"| Decision: hints shown | "
        f"{', '.join(k for k, on in dec['show_hints'].items() if on) or 'none'} |",
        f"| Decision: warning threshold | {dec['warning_threshold']} |",
        f"| Decision: explain only on demand | {dec['explain_on_demand']} |",
    ]
    return "\n".join(rows)


def tables(r: dict) -> list[str]:
    return [occlusion_table(r), hint_table(r), warning_table(r), check_table(r)]


def readme_tables(r: dict) -> list[str]:
    return [occlusion_table(r), hint_table(r)]


if __name__ == "__main__":
    for table in tables(load()):
        print(table, end="\n\n")
