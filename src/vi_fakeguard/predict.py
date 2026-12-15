"""Inference for the served system E2 (ADR-0005): claim + two retrieved article sentences.

A model directory holds the fine-tuned XLM-R (``model.safetensors``, ``config.json``), its
tokenizer files, ``retriever.json`` (the TF-IDF sentence retriever) and ``manifest.json`` with the
SHA-256 of every file. ``download_model`` fetches that directory from a GitHub Release.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from vi_fakeguard.explain import missing_items, occlusion
from vi_fakeguard.retrieval import retrieve, retrieve_sentences, vectorizer_from_dict
from vi_fakeguard.transformer import FinetuneConfig, encode

LABEL_NAMES = ("Supported", "Refuted", "Not Enough Information")
RELEASE_URL = "https://github.com/itsmarcusduong/vi-fakeguard/releases/download/{tag}/{name}"
DEFAULT_TAG = "e2-model-v1"
TOP_K = 2


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_manifest(model_dir: Path) -> dict:
    """Raise if a file listed in ``manifest.json`` is missing or differs."""
    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["files"].items():
        path = model_dir / name
        if not path.exists():
            raise FileNotFoundError(f"{name} missing from {model_dir}")
        if sha256(path) != expected["sha256"]:
            raise ValueError(f"{name}: checksum differs from the manifest")
    return manifest


def download_model(dest: Path, tag: str = DEFAULT_TAG) -> Path:  # pragma: no cover - network
    """Download the release assets listed in its manifest, then verify every checksum."""
    dest.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(
        RELEASE_URL.format(tag=tag, name="manifest.json"), dest / "manifest.json"
    )
    manifest = json.loads((dest / "manifest.json").read_text(encoding="utf-8"))
    for name, info in manifest["files"].items():
        path = dest / name
        if not path.exists() or sha256(path) != info["sha256"]:
            urllib.request.urlretrieve(RELEASE_URL.format(tag=tag, name=name), path)
    check_manifest(dest)
    return dest


@dataclass
class Verdict:
    label: str
    probabilities: dict[str, float]
    evidence: str


@dataclass
class Explanation:
    """A verdict with what it rests on (M6). ``drops[i]``: fall in the predicted label's
    probability when sentence ``i`` is removed; ``key``: index of the largest drop (None with
    fewer than two sentences); ``missing``: claim numbers and names absent from the evidence."""

    verdict: Verdict
    sentences: list[str]
    drops: list[float]
    key: int | None
    missing: dict[str, list[str]]


class Verifier:
    """Loads E2 once and verifies claims against an article."""

    def __init__(self, model, tokenizer, retriever, max_length: int = 256, device: str = "cpu"):
        self.model = model.to(device).eval()
        self.tokenizer = tokenizer
        self.retriever = retriever
        self.cfg = FinetuneConfig(max_length=max_length)
        self.device = device

    @classmethod
    def from_dir(cls, model_dir: Path, device: str = "cpu") -> Verifier:  # pragma: no cover
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        manifest = check_manifest(model_dir)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_dir, attn_implementation="eager"
        )
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        retriever = vectorizer_from_dict(
            json.loads((model_dir / "retriever.json").read_text(encoding="utf-8"))
        )
        return cls(model, tokenizer, retriever, manifest["max_length"], device)

    def evidence(self, claim: str, article: str) -> str:
        return retrieve(self.retriever, claim, article, TOP_K)

    def probabilities(self, claims: Sequence[str], evidences: Sequence[str]) -> list[list[float]]:
        import torch

        out: list[list[float]] = []
        with torch.no_grad():
            for start in range(0, len(claims), 32):
                pairs = list(
                    zip(claims[start : start + 32], evidences[start : start + 32], strict=True)
                )
                enc = encode(self.tokenizer, pairs, self.cfg).to(self.device)
                out.extend(torch.softmax(self.model(**enc).logits.float(), dim=-1).tolist())
        return out

    def verify(self, claim: str, article: str) -> Verdict:
        if not claim.strip() or not article.strip():
            raise ValueError("both a claim and an article are needed")
        evidence = self.evidence(claim, article)
        probs = self.probabilities([claim], [evidence])[0]
        best = max(range(len(probs)), key=probs.__getitem__)
        return Verdict(LABEL_NAMES[best], dict(zip(LABEL_NAMES, probs, strict=True)), evidence)

    def explain(self, claim: str, article: str) -> Explanation:
        """Verdict plus sentence occlusion and mismatch hints (protocol M6)."""
        if not claim.strip() or not article.strip():
            raise ValueError("both a claim and an article are needed")
        sentences, _ = retrieve_sentences(self.retriever, claim, article, TOP_K)
        evidence = " ".join(sentences)
        others = (
            [" ".join(s for j, s in enumerate(sentences) if j != i) for i in range(len(sentences))]
            if len(sentences) >= 2
            else []
        )
        probs = self.probabilities([claim] * (1 + len(others)), [evidence, *others])
        occ = occlusion(probs[0], probs[1:])
        verdict = Verdict(
            LABEL_NAMES[occ["label"]], dict(zip(LABEL_NAMES, probs[0], strict=True)), evidence
        )
        return Explanation(
            verdict, sentences, occ["drops"], occ["key"], missing_items(claim, evidence)
        )
