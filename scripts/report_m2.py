"""Tables for the M2 report and README, generated from the results files (never typed by hand).

Usage: ``python scripts/report_m2.py`` prints the tables; tests check they appear verbatim.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).parents[1]
SPLITS = ("train", "dev", "test")
LABELS = {"0": "Supported", "1": "Refuted", "2": "NEI"}


def load() -> tuple[dict, dict]:
    read = lambda n: json.loads((ROOT / "results" / n).read_text(encoding="utf-8"))  # noqa: E731
    return read("m2_audit.json"), read("m2_split.json")


def _pct(part: int, whole: int) -> str:
    return f"{100 * part / whole:.1f}%"


def overlap_table(audit: dict, split: dict) -> str:
    a = audit["checks"]
    pub = a["shared_articles_by_url_or_context"]
    new = split["shared_articles"]
    near_pub = a["near_duplicate_statements"]["test->train"]["0.90"]
    near_new = split["near_duplicate_statements"]["test->train"]["0.90"]
    rows = [
        "| | Published split | Article split (ADR-0003) |",
        "|---|---|---|",
        f"| Articles (train / dev / test) | {' / '.join(str(a['articles'][s]) for s in SPLITS)}"
        f" | {' / '.join(str(split['articles'][s]) for s in SPLITS)} |",
        f"| Rows (train / dev / test) | {' / '.join(str(a['rows'][s]) for s in SPLITS)}"
        f" | {' / '.join(str(split['rows'][s]) for s in SPLITS)} |",
        f"| Test articles also in train | {pub['test|train']['keys']} of {a['articles']['test']}"
        f" | {new['test|train']['keys']} of {split['articles']['test']} |",
        f"| Test rows from those articles | {pub['test|train']['rows_test']}"
        f" ({_pct(pub['test|train']['rows_test'], a['rows']['test'])})"
        f" | {new['test|train']['rows_test']} |",
        f"| Test statements with a near-duplicate in train (cosine >= 0.90) | {near_pub}"
        f" | {near_new} |",
    ]
    return "\n".join(rows)


def label_table(split: dict) -> str:
    rows = ["| Split | " + " | ".join(LABELS.values()) + " |", "|---|---|---|---|"]
    for s in SPLITS:
        counts = split["labels"][s]
        total = split["rows"][s]
        cells = [f"{counts.get(k, 0)} ({_pct(counts.get(k, 0), total)})" for k in LABELS]
        rows.append(f"| {s} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def cue_table(audit: dict) -> str:
    cues = audit["checks"]["train_label_cues"]
    rows = [
        "| Label (published train split) | Rows | Mean words | Share with a negation word |",
        "|---|---|---|---|",
    ]
    for k, name in LABELS.items():
        c = cues[k]
        rows.append(f"| {name} | {c['rows']} | {c['mean_words']:.1f} | {c['negation_share']:.1%} |")
    return "\n".join(rows)


def tables(audit: dict, split: dict) -> list[str]:
    return [overlap_table(audit, split), label_table(split), cue_table(audit)]


def readme_tables(audit: dict, split: dict) -> list[str]:
    return [overlap_table(audit, split)]


if __name__ == "__main__":
    for table in tables(*load()):
        print(table, end="\n\n")
