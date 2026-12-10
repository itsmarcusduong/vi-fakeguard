"""Shared helpers for experiment runners: provenance and per-row scoring."""

from __future__ import annotations

import os
import platform
import subprocess
from datetime import datetime, timezone

from vi_fakeguard.metrics import accuracy, macro_f1, per_label_f1

LABELS = (0, 1, 2)


def library_versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for name in ("scikit-learn", "scipy", "numpy", "datasets", "transformers", "torch"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


def provenance() -> dict:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    return {
        "git_commit": commit,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": {
            "python": platform.python_version(),
            "runner": os.environ.get("RUNNER_NAME")
            or os.environ.get("VI_FAKEGUARD_RUNNER", "local"),
            "run_id": os.environ.get("GITHUB_RUN_ID"),
            "libraries": library_versions(),
        },
    }


def scores(gold, pred) -> dict:
    return {
        "macro_f1": round(macro_f1(gold, pred, LABELS), 4),
        "accuracy": round(accuracy(gold, pred), 4),
        "per_label_f1": [round(x, 4) for x in per_label_f1(gold, pred, LABELS)],
    }


def rows_block(split: dict) -> dict:
    """Ids, gold labels and article groups of an evaluation split (no text)."""
    return {"id": split["id"], "gold": [int(y) for y in split["labels"]], "group": split["group"]}
