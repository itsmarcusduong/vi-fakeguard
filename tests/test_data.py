import pytest

from vi_fakeguard.data import SplitMismatch, article_group, assign_rows


def _records(ids, labels, urls):
    n = len(ids)
    return {
        "index": ids,
        "Statement": [f"s{i}" for i in ids],
        "Evidence": [f"e{i}" for i in ids],
        "Context": [f"c{u}" for u in urls],
        "Url": [f"https://x.vn/{u}" for u in urls],
        "labels": labels,
        "unused": [None] * n,
    }


RECORDS = {
    "train": _records([1, 2, 3, 4], [0, 1, 2, 0], ["a", "a", "b", "c"]),
    "test": _records([5, 6], [1, 2], ["b", "d"]),
}
MANIFEST = {
    "id_column": "index",
    "rows": {"train": 3, "dev": 1, "test": 2},
    "labels": {"train": {"0": 1, "1": 1, "2": 1}, "dev": {"0": 1}, "test": {"1": 1, "2": 1}},
    "ids": {"train": [1, 2, 6], "dev": [4], "test": [3, 5]},
}


def test_assign_rows_regroups_by_manifest():
    out = assign_rows(RECORDS, MANIFEST)
    assert out["test"]["id"] == [3, 5]
    assert out["test"]["Statement"] == ["s3", "s5"]
    assert out["dev"]["labels"] == [0]
    assert out["test"]["group"][0] == out["test"]["group"][1] == article_group("https://x.vn/b", "")


def test_article_group_is_text_free_and_stable():
    g = article_group("https://www.x.vn/a/", "body")
    assert g == article_group("http://x.vn/a", "other body") and len(g) == 12 and "x.vn" not in g


@pytest.mark.parametrize(
    "change",
    [
        lambda m: m["rows"].update(train=4),
        lambda m: m["labels"]["dev"].update({"0": 2}),
        lambda m: m["ids"].update(dev=[99]),
    ],
)
def test_assign_rows_stops_on_any_mismatch(change):
    manifest = {k: (dict(v) if isinstance(v, dict) else v) for k, v in MANIFEST.items()}
    manifest["labels"] = {k: dict(v) for k, v in MANIFEST["labels"].items()}
    change(manifest)
    with pytest.raises(SplitMismatch):
        assign_rows(RECORDS, manifest)


def test_assign_rows_stops_on_missing_rows():
    records = {"train": _records([1, 2, 3, 4], [0, 1, 2, 0], ["a", "a", "b", "c"])}
    with pytest.raises(SplitMismatch):
        assign_rows(records, MANIFEST)


def test_assign_rows_stops_on_unknown_row():
    records = dict(RECORDS)
    records["extra"] = _records([7], [0], ["z"])
    with pytest.raises(SplitMismatch, match="not in the split manifest"):
        assign_rows(records, MANIFEST)
