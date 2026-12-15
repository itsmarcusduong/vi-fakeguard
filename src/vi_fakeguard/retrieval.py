"""Evidence retrieval inside the article: pick the sentences most similar to the claim (M4).

No gold evidence is used. Similarity is TF-IDF cosine over word 1-2-grams, with the vectoriser
fitted on the training contexts only.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from vi_fakeguard.audit import normalize_text

_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+(?=[\"“'(]?[A-ZÀ-Ỹ0-9])")


def split_sentences(text: str) -> list[str]:
    """Split on . ! ? … followed by whitespace and an upper-case letter or digit."""
    return [s.strip() for s in _SENTENCE_END.split((text or "").strip()) if s.strip()]


def fit_vectorizer(train_contexts: Sequence[str]):
    from sklearn.feature_extraction.text import TfidfVectorizer

    sentences = [normalize_text(s) for c in train_contexts for s in split_sentences(c)]
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(sentences)


def rank_sentences(vectorizer, claim: str, sentences: Sequence[str], k: int) -> list[int]:
    """Indices of the ``k`` sentences most similar to ``claim``, most similar first.

    Ties keep the earlier sentence.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    if not sentences:
        return []
    vectors = vectorizer.transform([normalize_text(s) for s in sentences])
    query = vectorizer.transform([normalize_text(claim)])
    sims = (vectors @ query.T).toarray().ravel()
    return sorted(range(len(sentences)), key=lambda i: (-sims[i], i))[:k]


def retrieve_sentences(vectorizer, claim: str, context: str, k: int) -> tuple[list[str], int]:
    """The retrieved sentences in article order, and the position among them of the top-ranked one.

    An empty context gives ``([], -1)``.
    """
    sentences = split_sentences(context)
    ranked = rank_sentences(vectorizer, claim, sentences, k)
    if not ranked:
        return [], -1
    chosen = sorted(ranked)
    return [sentences[i] for i in chosen], chosen.index(ranked[0])


def retrieve(vectorizer, claim: str, context: str, k: int) -> str:
    """The ``k`` sentences of ``context`` most similar to ``claim``, joined in article order.

    Ties keep the earlier sentence. An empty context gives an empty string.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    return " ".join(retrieve_sentences(vectorizer, claim, context, k)[0])


def token_recall(gold: str, retrieved: str) -> float:
    """Share of the gold evidence's word types that also appear in the retrieved text."""
    gold_tokens = set(normalize_text(gold).split())
    if not gold_tokens:
        return 0.0
    return len(gold_tokens & set(normalize_text(retrieved).split())) / len(gold_tokens)


def vectorizer_to_dict(vectorizer) -> dict:
    """Everything needed to rebuild a fitted vectoriser, as plain JSON types."""
    return {
        "ngram_range": list(vectorizer.ngram_range),
        "sublinear_tf": bool(vectorizer.sublinear_tf),
        "vocabulary": {term: int(i) for term, i in vectorizer.vocabulary_.items()},
        "idf": [float(x) for x in vectorizer.idf_],
    }


def vectorizer_from_dict(data: dict):
    """Rebuild a vectoriser saved by ``vectorizer_to_dict``; no refitting."""
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer

    vectorizer = TfidfVectorizer(
        ngram_range=tuple(data["ngram_range"]),
        sublinear_tf=data["sublinear_tf"],
        vocabulary=data["vocabulary"],
    )
    vectorizer.idf_ = np.asarray(data["idf"], dtype=np.float64)
    return vectorizer
