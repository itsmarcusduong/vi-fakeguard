"""M2 data audit of ViFactCheck (protocol: docs/protocols/m2_data_audit.md).

Downloads the dataset at a recorded revision, runs the checks in ``vi_fakeguard.audit`` and writes
``results/m2_audit.json``. The file holds counts and row identifiers only, no dataset text.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from vi_fakeguard import audit

DATASET = "tranthaihoa/vifactcheck"
REVISION = os.environ.get("DATASET_REVISION", "main")  # pinned after the first run (protocol)
OUT = Path("results/m2_audit.json")
REQUIRED = ("Statement", "Context", "Evidence", "labels", "Url")
THRESHOLDS = (0.8, 0.9, 0.95)
MAX_DROP_SHARE = 0.20


def git_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()


def load():  # pragma: no cover - needs network
    from datasets import load_dataset
    from huggingface_hub import HfApi

    info = HfApi().dataset_info(DATASET, revision=REVISION)
    ds = load_dataset(DATASET, revision=info.sha)
    card = info.card_data.to_dict() if info.card_data else {}
    splits = {audit.canonical_split(name): ds[name] for name in ds}
    missing = {s: [c for c in REQUIRED if c not in d.column_names] for s, d in splits.items()}
    if any(missing.values()):
        cols = {s: d.column_names for s, d in splits.items()}
        raise SystemExit(f"missing columns {missing}; columns are {cols}")
    return info.sha, card.get("license"), {s: d.to_dict() for s, d in splits.items()}


def analyse(data: dict[str, dict[str, list]]) -> dict:
    keys = {
        s: [audit.article_key(u, c) for u, c in zip(d["Url"], d["Context"], strict=True)]
        for s, d in data.items()
    }
    ctx = {s: [audit.text_key(c) for c in d["Context"]] for s, d in data.items()}
    drop = audit.article_disjoint_drop(keys)
    rows = {s: len(d["labels"]) for s, d in data.items()}
    drop_share = {s: len(v) / rows[s] for s, v in drop.items()}
    statements = {s: d["Statement"] for s, d in data.items()}
    near = {
        f"{s}->train": audit.near_duplicate_counts(statements[s], statements["train"], THRESHOLDS)
        for s in data
        if s != "train"
    }
    id_col = "annotation_id" if "annotation_id" in data["train"] else "index"
    return {
        "rows": rows,
        "labels": {
            s: dict(sorted(Counter(map(str, d["labels"])).items())) for s, d in data.items()
        },
        "missing_url": {
            s: sum(not audit.normalize_url(u) for u in d["Url"]) for s, d in data.items()
        },
        "articles": {s: len(set(k)) for s, k in keys.items()},
        "claims_per_article": {s: audit.group_sizes(k) for s, k in keys.items()},
        "shared_articles_by_url_or_context": audit.shared_keys(keys),
        "shared_articles_by_context_only": audit.shared_keys(ctx),
        # same article text under several URLs would hide overlap from the URL key
        "urls_per_context": {
            s: audit.group_sizes([c for c, _ in set(zip(ctx[s], keys[s], strict=True))])
            for s in data
        },
        "exact_duplicate_statements": audit.exact_duplicates(statements),
        "near_duplicate_statements": near,
        "evidence_in_context": {
            s: round(audit.evidence_in_context(d["Evidence"], d["Context"]), 4)
            for s, d in data.items()
        },
        "train_label_cues": audit.label_cues(data["train"]["Statement"], data["train"]["labels"]),
        "article_disjoint_drop": {
            "rows": {s: len(v) for s, v in drop.items()},
            "share": {s: round(v, 4) for s, v in drop_share.items()},
            "ids_first_20": {s: [data[s][id_col][i] for i in v[:20]] for s, v in drop.items()},
            "exceeds_max_share": any(v > MAX_DROP_SHARE for v in drop_share.values()),
        },
    }


def main() -> None:  # pragma: no cover - needs network
    sha, license_, data = load()
    if set(data) != {"train", "dev", "test"}:
        raise SystemExit(f"expected train/dev/test, got {sorted(data)}")
    result = {
        "experiment": "m2_data_audit",
        "protocol": "docs/protocols/m2_data_audit.md",
        "dataset": {"name": DATASET, "revision": sha, "card_license": license_},
        "git_commit": git_commit(),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": {
            "python": platform.python_version(),
            "runner": os.environ.get("RUNNER_NAME")
            or os.environ.get("VI_FAKEGUARD_RUNNER", "local"),
            "run_id": os.environ.get("GITHUB_RUN_ID"),
        },
        "checks": analyse(data),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(OUT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    sys.exit(main())
