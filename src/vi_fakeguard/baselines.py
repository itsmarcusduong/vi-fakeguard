"""Majority-class and TF-IDF + logistic regression baselines (M3)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from vi_fakeguard.audit import normalize_text


def majority_label(labels: Sequence[int]) -> int:
    """Most frequent label; the smallest label wins a tie."""
    counts = Counter(labels)
    return min(counts, key=lambda y: (-counts[y], y))


def tfidf_logreg(
    train_fields: Sequence[Sequence[str]],
    train_labels: Sequence[int],
    eval_fields: dict[str, Sequence[Sequence[str]]],
    c: float,
    seed: int = 0,
) -> dict[str, list[int]]:
    """Fit one TF-IDF (word 1-2-grams) per text field on train, logistic regression on top.

    ``train_fields`` is a list of fields, each a list of texts (one field: the claim; two: claim and
    evidence). Every field gets its own vocabulary, so words in the evidence and in the claim are
    separate features. Returns predictions for every named evaluation set.
    """
    from scipy.sparse import hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    if not train_fields or any(len(f) != len(train_labels) for f in train_fields):
        raise ValueError("every field needs one text per training label")
    vectorizers = [
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(
            [normalize_text(t) for t in field]
        )
        for field in train_fields
    ]

    def features(fields: Sequence[Sequence[str]]):
        if len(fields) != len(vectorizers):
            raise ValueError("evaluation set has a different number of fields than train")
        return hstack(
            [
                v.transform([normalize_text(t) for t in f])
                for v, f in zip(vectorizers, fields, strict=True)
            ]
        ).tocsr()

    # scikit-learn 1.10 renamed the inverse strength C to alpha = 1 / C; both give the same model.
    strength = {"alpha": 1 / c} if "alpha" in LogisticRegression().get_params() else {"C": c}
    model = LogisticRegression(**strength, max_iter=5000, random_state=seed)
    model.fit(features(train_fields), list(train_labels))
    return {name: [int(y) for y in model.predict(features(f))] for name, f in eval_fields.items()}
