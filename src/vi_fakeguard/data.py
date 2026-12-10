"""The article-disjoint split of ADR-0003, rebuilt from the dataset and the committed id lists.

``assign_rows`` is the reproduction gate of every model milestone: the rebuilt split must match
``results/m2_split.json`` exactly (rows, labels, ids), otherwise the run stops.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

from vi_fakeguard.audit import article_key

DATASET = "tranthaihoa/vifactcheck"
REVISION = "2df623632299a3459ad95feeff9ac67d7205a42a"
SPLIT_FILE = Path(__file__).parents[2] / "results" / "m2_split.json"
SPLITS = ("train", "dev", "test")
COLUMNS = ("Statement", "Evidence", "Context", "Url", "labels")


class SplitMismatch(RuntimeError):
    """The rebuilt split differs from the committed one."""


def article_group(url: str | None, context: str | None) -> str:
    """Short, text-free article identifier used for grouped bootstrap."""
    return hashlib.sha1(article_key(url, context).encode("utf-8")).hexdigest()[:12]


def assign_rows(
    records_by_split: Mapping[str, Mapping[str, Sequence]], manifest: Mapping
) -> dict[str, dict[str, list]]:
    """Pool the published splits and regroup rows by the manifest's id lists."""
    id_col = manifest["id_column"]
    where = {i: s for s in SPLITS for i in manifest["ids"][s]}
    out = {s: {c: [] for c in (*COLUMNS, "id", "group")} for s in SPLITS}
    seen = 0
    for records in records_by_split.values():
        for row in range(len(records[id_col])):
            rid = records[id_col][row]
            if rid not in where:
                raise SplitMismatch(f"row id {rid!r} is not in the split manifest")
            target = out[where[rid]]
            for col in COLUMNS:
                target[col].append(records[col][row])
            target["id"].append(rid)
            target["group"].append(article_group(records["Url"][row], records["Context"][row]))
            seen += 1
    for s in SPLITS:
        rows = len(out[s]["id"])
        labels = dict(sorted(Counter(str(y) for y in out[s]["labels"]).items()))
        if rows != manifest["rows"][s] or labels != manifest["labels"][s]:
            raise SplitMismatch(
                f"{s}: rebuilt {rows} rows {labels}, manifest {manifest['rows'][s]}"
            )
    # Every row was placed by the manifest, so ids per split match it once no row is missing.
    if seen != len(where):
        raise SplitMismatch(f"rebuilt {seen} rows, manifest lists {len(where)}")
    return out


def load_article_split(
    split_file: Path = SPLIT_FILE,
) -> dict[str, dict[str, list]]:  # pragma: no cover
    """Download the pinned dataset revision and rebuild the ADR-0003 split (needs network)."""
    from datasets import load_dataset

    manifest = json.loads(split_file.read_text(encoding="utf-8"))
    if manifest["dataset"]["revision"] != REVISION:
        raise SplitMismatch("manifest revision differs from the pinned revision")
    ds = load_dataset(DATASET, revision=REVISION)
    return assign_rows({name: ds[name].to_dict() for name in ds}, manifest)
