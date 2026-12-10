"""Structural checks on a claim-verification dataset: article overlap, duplicates, label cues.

All functions take plain Python lists so they can be tested without downloading the data. Nothing
here returns dataset text: results hold counts and row identifiers only.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from urllib.parse import urlsplit

SPLIT_PRIORITY = ("test", "dev", "train")  # rows are never removed from an earlier split here
NEGATION_WORDS = ("không", "chưa", "chẳng", "chả")


def normalize_text(text: str | None) -> str:
    """NFC, lowercase, punctuation removed, whitespace collapsed."""
    text = unicodedata.normalize("NFC", text or "").lower()
    text = "".join(c if c.isalnum() or c.isspace() else " " for c in text)
    return " ".join(text.split())


def normalize_url(url: str | None) -> str:
    """Scheme, ``www.``, query, fragment and trailing slash removed; host lowercased."""
    url = (url or "").strip()
    if not url:
        return ""
    parts = urlsplit(url if "://" in url else "https://" + url)
    host = parts.netloc.lower().removeprefix("www.")
    return f"{host}{parts.path.rstrip('/')}"


def text_key(text: str | None) -> str:
    return "ctx:" + hashlib.sha1(normalize_text(text).encode("utf-8")).hexdigest()[:16]


def article_key(url: str | None, context: str | None) -> str:
    """The normalized URL; the hash of the normalized context when the URL is missing."""
    return normalize_url(url) or text_key(context)


def shared_keys(keys_by_split: Mapping[str, Sequence[str]]) -> dict[str, dict[str, int]]:
    """For every pair of splits: keys present in both, and rows of each split carrying them."""
    sets = {s: set(k) for s, k in keys_by_split.items()}
    out = {}
    names = sorted(keys_by_split)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            common = sets[a] & sets[b]
            out[f"{a}|{b}"] = {
                "keys": len(common),
                f"rows_{a}": sum(k in common for k in keys_by_split[a]),
                f"rows_{b}": sum(k in common for k in keys_by_split[b]),
            }
    return out


def group_sizes(keys: Sequence[str]) -> dict[str, int]:
    """Histogram of rows per key, as ``{"rows per group": number of groups}``."""
    sizes = Counter(Counter(keys).values())
    return {str(n): sizes[n] for n in sorted(sizes)}


def article_disjoint_drop(keys_by_split: Mapping[str, Sequence[str]]) -> dict[str, list[int]]:
    """Row positions to drop so that no key is in two splits, never touching ``test``.

    A key seen in an earlier split of ``SPLIT_PRIORITY`` is removed from every later split.
    """
    unknown = set(keys_by_split) - set(SPLIT_PRIORITY)
    if unknown:
        raise ValueError(f"unexpected split names: {sorted(unknown)}")
    seen: set[str] = set()
    drop = {}
    for split in SPLIT_PRIORITY:
        keys = keys_by_split.get(split, [])
        drop[split] = [i for i, k in enumerate(keys) if k in seen]
        seen |= set(keys)
    return {s: v for s, v in drop.items() if s in keys_by_split}


def exact_duplicates(texts_by_split: Mapping[str, Sequence[str]]) -> dict:
    """Normalized statements repeated within a split, and shared between splits."""
    norm = {s: [normalize_text(t) for t in texts] for s, texts in texts_by_split.items()}
    within = {s: sum(n - 1 for n in Counter(v).values() if n > 1) for s, v in norm.items()}
    return {"within_split_extra_rows": within, "between_splits": shared_keys(norm)}


def near_duplicate_counts(
    query: Sequence[str], reference: Sequence[str], thresholds: Sequence[float]
) -> dict[str, int]:
    """Rows of ``query`` whose most similar ``reference`` row reaches each cosine threshold.

    Similarity: TF-IDF over character 3-5-grams within word boundaries, fitted on both lists.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    q = [normalize_text(t) for t in query]
    r = [normalize_text(t) for t in reference]
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(q + r)
    sims = (vectorizer.transform(q) @ vectorizer.transform(r).T).max(axis=1).toarray().ravel()
    return {f"{t:.2f}": int((sims >= t - 1e-9).sum()) for t in thresholds}


def evidence_in_context(evidence: Sequence[str], context: Sequence[str]) -> float:
    """Share of rows whose normalized evidence is a substring of the normalized context."""
    if len(evidence) != len(context) or not evidence:
        raise ValueError("evidence and context must be non-empty and of equal length")
    hits = sum(
        normalize_text(e) in normalize_text(c) for e, c in zip(evidence, context, strict=True)
    )
    return hits / len(evidence)


def label_cues(statements: Sequence[str], labels: Sequence[int]) -> dict[str, dict[str, float]]:
    """Per label: rows, mean length in words, share of statements with a negation word."""
    if len(statements) != len(labels):
        raise ValueError("statements and labels differ in length")
    out = {}
    for label in sorted(set(labels)):
        rows = [
            normalize_text(s).split() for s, y in zip(statements, labels, strict=True) if y == label
        ]
        out[str(label)] = {
            "rows": len(rows),
            "mean_words": sum(map(len, rows)) / len(rows),
            "negation_share": sum(any(w in NEGATION_WORDS for w in r) for r in rows) / len(rows),
        }
    return out


_SPLIT_ALIASES = {
    "train": "train",
    "dev": "dev",
    "validation": "dev",
    "valid": "dev",
    "test": "test",
}


def canonical_split(name: str) -> str:
    key = re.sub(r"[^a-z]", "", name.lower())
    if key not in _SPLIT_ALIASES:
        raise ValueError(f"unknown split name {name!r}")
    return _SPLIT_ALIASES[key]


def article_split(
    keys: Sequence[str], seed: str, test_share: float = 0.2, dev_share: float = 0.1
) -> dict[str, str]:
    """Assign every article key to ``test``, ``dev`` or ``train`` (ADR-0003).

    Articles are ordered by ``sha256(seed:key)``; test takes articles until it holds at least
    ``test_share`` of the rows, then dev until ``dev_share``, the rest go to train. The order does
    not depend on library versions, so the split is the same on every machine.
    """
    if not keys:
        raise ValueError("keys is empty")
    if not (test_share > 0 and dev_share > 0 and test_share + dev_share < 1):
        raise ValueError("shares must be positive and sum to less than 1")
    rows = Counter(keys)
    order = sorted(rows, key=lambda k: hashlib.sha256(f"{seed}:{k}".encode()).hexdigest())
    targets = (("test", test_share * len(keys)), ("dev", dev_share * len(keys)))
    assignment, filled, stage = {}, 0, 0
    for key in order:
        while stage < len(targets) and filled >= targets[stage][1]:
            stage, filled = stage + 1, 0
        assignment[key] = targets[stage][0] if stage < len(targets) else "train"
        filled += rows[key]
    return assignment
