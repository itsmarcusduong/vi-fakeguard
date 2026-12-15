"""Explanations for the demo's verdicts (M6, protocol: docs/protocols/m6_explanations.md).

Two kinds, kept apart on purpose:
- sentence occlusion measures the model: how much the predicted label's probability falls when one
  retrieved sentence is removed;
- mismatch hints are rules, not the model: numbers and multi-word names in the claim that the
  evidence does not contain.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from vi_fakeguard.audit import normalize_text
from vi_fakeguard.retrieval import token_recall

NUMBER = re.compile(r"\d+(?:[.,]\d+)*%?")
_EDGE = "\"'“”‘’()[]{},.;:!?…"
GOLD_GAP = 0.2
THRESHOLD_GRID = tuple(round(0.40 + 0.05 * i, 2) for i in range(11))
MIN_CLAIMS = 30


def occlusion(full: Sequence[float], without: Sequence[Sequence[float]]) -> dict:
    """Predicted label, per-sentence probability drops and the key sentence.

    ``full`` holds the label probabilities with every sentence; ``without[i]`` those with sentence
    ``i`` removed. The key sentence has the largest drop (tie: the earlier one); with fewer than two
    sentences there is no occlusion and ``key`` is None.
    """
    label = max(range(len(full)), key=full.__getitem__)
    drops = [full[label] - p[label] for p in without]
    key = max(range(len(drops)), key=lambda i: (drops[i], -i)) if len(drops) >= 2 else None
    flips = [max(range(len(p)), key=p.__getitem__) != label for p in without]
    return {"label": label, "drops": drops, "key": key, "flips": flips}


def gold_closer(gold: str, sentences: Sequence[str], gap: float = GOLD_GAP) -> int | None:
    """Index of the sentence (of two) that covers more of the gold evidence, if clearly so."""
    if len(sentences) != 2:
        return None
    r = [token_recall(gold, s) for s in sentences]
    if abs(r[0] - r[1]) < gap:
        return None
    return 0 if r[0] > r[1] else 1


def _contains(evidence_norm: str, item: str) -> bool:
    item_norm = normalize_text(item)
    return bool(item_norm) and f" {item_norm} " in f" {evidence_norm} "


def claim_numbers(claim: str) -> list[str]:
    seen: list[str] = []
    for item in NUMBER.findall(claim or ""):
        if item not in seen:
            seen.append(item)
    return seen


def claim_names(claim: str) -> list[str]:
    """Runs of two or more consecutive capitalised tokens, ignoring the claim's first token.

    Punctuation after a token (comma, full stop...) ends the run.
    """
    names: list[str] = []
    current: list[str] = []

    def flush() -> None:
        if len(current) >= 2 and " ".join(current) not in names:
            names.append(" ".join(current))
        current.clear()

    for i, raw in enumerate((claim or "").split()):
        word = raw.strip(_EDGE)
        if i > 0 and word and word[0].isupper():
            current.append(word)
            if raw.rstrip("\"'”’)") != raw.rstrip("\"'”’),.;:!?…"):
                flush()
        else:
            flush()
    flush()
    return names


def missing_items(claim: str, evidence: str) -> dict[str, list[str]]:
    """Numbers and names of the claim that do not occur in the evidence (after normalisation)."""
    norm = normalize_text(evidence)
    return {
        "numbers": [x for x in claim_numbers(claim) if not _contains(norm, x)],
        "names": [x for x in claim_names(claim) if not _contains(norm, x)],
    }


def choose_threshold(
    max_prob: Sequence[float],
    correct: Sequence[bool],
    grid: Sequence[float] = THRESHOLD_GRID,
    min_claims: int = MIN_CLAIMS,
) -> float | None:
    """Largest t whose claims with max probability below t are at least ``min_claims`` and are
    right less than half of the time; None if no t qualifies."""
    chosen = None
    for t in grid:
        below = [c for m, c in zip(max_prob, correct, strict=True) if m < t]
        if len(below) >= min_claims and sum(below) / len(below) < 0.5:
            chosen = t
    return chosen


def warning_stats(max_prob: Sequence[float], correct: Sequence[bool], t: float) -> dict:
    below = [c for m, c in zip(max_prob, correct, strict=True) if m < t]
    above = [c for m, c in zip(max_prob, correct, strict=True) if m >= t]
    return {
        "threshold": t,
        "share_warned": len(below) / len(max_prob),
        "accuracy_warned": sum(below) / len(below) if below else None,
        "accuracy_not_warned": sum(above) / len(above) if above else None,
    }


# What the demo shows, as decided by the M6 run on dev (results/m6_explanations.json, "decisions").
# tests/test_app.py checks these values against that file.
DEMO = {
    "occlusion_wording": "relied_on_most",
    "show_hints": {"numbers": True, "names": True},
    "warning_threshold": 0.9,
    "explain_on_demand": False,
}
