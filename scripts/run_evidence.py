"""M4: XLM-R reading the claim together with evidence (protocol: docs/protocols/m4_evidence.md).

E1 reads (claim, gold evidence); E2 reads (claim, the two article sentences most similar to the
claim). Same model, budget and determinism as B3e (M3.1), so E1 - B3e is the effect of adding gold
evidence and E2 - E1 the effect of retrieving it. Reproduction gate: seed 13 of B3e is retrained
and must give exactly the dev predictions stored in ``results/m31_transformer_budget.json``.
Writes ``results/m4_evidence.json`` after the gate and after each variant.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic cuBLAS
sys.path.insert(0, str(Path(__file__).parent))

from run_transformer import (  # noqa: E402
    MODEL,
    SEEDS,
    finetune_seeds,
    median_seed,
    result_header,
    summary,
)

from vi_fakeguard.retrieval import fit_vectorizer, retrieve, token_recall  # noqa: E402
from vi_fakeguard.transformer import FinetuneConfig  # noqa: E402

OUT = Path("results/m4_evidence.json")
REFERENCE = Path("results/m31_transformer_budget.json")
GATE_SEED = 13
TOP_K = 2
CLAIM_CFG = FinetuneConfig(epochs=15, deterministic=True)  # B3e, as in M3.1
PAIR_CFG = replace(CLAIM_CFG, max_length=256)


def check_gate(reference: dict, rerun: dict) -> dict:
    expected = reference["seeds"][str(GATE_SEED)]["predictions"]["dev"]
    return {
        "seed": GATE_SEED,
        "rule": "B3e seed 13 re-trained gives exactly the stored dev predictions",
        "passed": rerun["predictions"]["dev"] == expected,
        "rerun_dev_macro_f1": rerun["dev"]["macro_f1"],
        "stored_dev_macro_f1": reference["seeds"][str(GATE_SEED)]["dev"]["macro_f1"],
    }


def add_retrieved(split: dict, k: int = TOP_K) -> dict:
    """Add a ``Retrieved`` column (top-k sentences of the context) and recall statistics."""
    vectorizer = fit_vectorizer(split["train"]["Context"])
    stats = {}
    for name, part in split.items():
        part["Retrieved"] = [
            retrieve(vectorizer, c, ctx, k)
            for c, ctx in zip(part["Statement"], part["Context"], strict=True)
        ]
        recall = [
            token_recall(g, r) for g, r in zip(part["Evidence"], part["Retrieved"], strict=True)
        ]
        stats[name] = {
            "mean_gold_token_recall": round(statistics.mean(recall), 4),
            "share_full_recall": round(sum(r == 1.0 for r in recall) / len(recall), 4),
            "mean_retrieved_words": round(
                statistics.mean(len(r.split()) for r in part["Retrieved"]), 1
            ),
        }
    return stats


def pairs(field: str):
    def build(part: dict) -> list[tuple[str, str]]:
        return list(zip(part["Statement"], part[field], strict=True))

    return build


def main() -> None:  # pragma: no cover - needs a GPU and network
    import torch

    from vi_fakeguard.data import load_article_split

    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    revision = reference["model"]["revision"]
    split = load_article_split()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    result = result_header(
        split, "m4_evidence", "docs/protocols/m4_evidence.md", revision, PAIR_CFG
    )
    result["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    OUT.parent.mkdir(parents=True, exist_ok=True)

    def save(status: str) -> None:
        result["status"] = status
        OUT.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")

    rerun = finetune_seeds(split, [replace(CLAIM_CFG, seed=GATE_SEED)], MODEL, revision, device)[
        str(GATE_SEED)
    ]
    result["reproduction_gate"] = check_gate(reference, rerun)
    if not result["reproduction_gate"]["passed"]:
        save("FAILED: reproduction gate")
        raise SystemExit(f"reproduction gate failed: {result['reproduction_gate']}")
    result["retrieval"] = {"k": TOP_K, "method": "TF-IDF word 1-2-grams, fit on train contexts"}
    result["retrieval"]["stats"] = add_retrieved(split)
    result["variants"] = {}
    save("running")
    for name, field in (("E1_gold", "Evidence"), ("E2_retrieved", "Retrieved")):
        per_seed = finetune_seeds(
            split,
            [replace(PAIR_CFG, seed=s) for s in SEEDS],
            MODEL,
            revision,
            device,
            inputs=pairs(field),
        )
        result["variants"][name] = {
            "evidence": field,
            "seeds": per_seed,
            "representative_seed": median_seed(per_seed),
            "summary": {"dev": summary(per_seed, "dev"), "test": summary(per_seed, "test")},
        }
        save("running")
        print(name, result["variants"][name]["summary"], flush=True)
    save("complete")


if __name__ == "__main__":
    sys.exit(main())
