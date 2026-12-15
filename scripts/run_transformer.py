"""M3 claim-only transformer on the article split (protocol: docs/protocols/m3_baselines.md).

B3: xlm-roberta-base fine-tuned on the claim alone, three seeds. The epoch is chosen per seed on
dev; test is predicted once per seed. Writes ``results/m3_transformer.json`` with per-row
predictions. Runs on a Kaggle T4 through the ``kaggle`` workflow (job ``m3_transformer``).
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from _common import provenance, rows_block, scores  # noqa: E402

from vi_fakeguard.data import DATASET, REVISION  # noqa: E402
from vi_fakeguard.transformer import FinetuneConfig  # noqa: E402

OUT = Path("results/m3_transformer.json")
MODEL = "FacebookAI/xlm-roberta-base"
SEEDS = (13, 42, 87)


def median_seed(per_seed: dict[str, dict]) -> str:
    """Seed whose dev macro-F1 is the median of the three; it represents B3 in paired tests."""
    ranked = sorted(per_seed, key=lambda s: (per_seed[s]["dev"]["macro_f1"], int(s)))
    return ranked[len(ranked) // 2]


def summary(per_seed: dict[str, dict], split: str) -> dict:
    values = [r[split]["macro_f1"] for r in per_seed.values()]
    return {"mean": round(statistics.mean(values), 4), "min": min(values), "max": max(values)}


def claim_only(part: dict) -> list[str]:
    return list(part["Statement"])


def finetune_seeds(
    split, cfgs, model_name, revision, device, inputs=claim_only
) -> dict[str, dict]:  # pragma: no cover
    """Fine-tune one model per config; test is predicted once per config.

    ``inputs`` maps a split part to model inputs: claims, or (claim, evidence) pairs (M4).
    """
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from vi_fakeguard.transformer import finetune, predict, seeded_model

    train, dev, test = split["train"], split["dev"], split["test"]
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    per_seed = {}
    for cfg in cfgs:
        # Deterministic runs need the plain ("eager") attention: the default fused attention has
        # no deterministic backward pass on GPU (M3.1 Amendment 2). M3 used the default.
        extra = {"attn_implementation": "eager"} if cfg.deterministic else {}
        # The head is initialised at random here, so the seed is set first (Amendment 3).
        model = seeded_model(
            lambda extra=extra: AutoModelForSequenceClassification.from_pretrained(
                model_name, revision=revision, num_labels=3, **extra
            ),
            cfg,
        )
        start = time.perf_counter()
        model, history, dev_pred = finetune(
            model,
            tokenizer,
            (inputs(train), [int(y) for y in train["labels"]]),
            (inputs(dev), [int(y) for y in dev["labels"]]),
            cfg,
            device,
        )
        test_pred = predict(model, tokenizer, inputs(test), cfg, device)
        per_seed[str(cfg.seed)] = {
            "history": history,
            "seconds": round(time.perf_counter() - start, 1),
            "dev": scores(dev["labels"], dev_pred),
            "test": scores(test["labels"], test_pred),
            "predictions": {"dev": dev_pred, "test": test_pred},
        }
        print(cfg.seed, per_seed[str(cfg.seed)]["dev"], per_seed[str(cfg.seed)]["test"], flush=True)
        del model
        torch.cuda.empty_cache()
    return per_seed


def result_header(split, experiment: str, protocol: str, revision: str, cfg) -> dict:
    return {
        "experiment": experiment,
        "protocol": protocol,
        "dataset": {"name": DATASET, "revision": REVISION, "split": "results/m2_split.json"},
        "model": {"name": MODEL, "revision": revision, "input": "Statement"},
        "config": {k: v for k, v in asdict(cfg).items() if k != "seed"},
        **provenance(),
        "gate": {s: len(split[s]["id"]) for s in ("train", "dev", "test")},
        "rows": {"dev": rows_block(split["dev"]), "test": rows_block(split["test"])},
    }


def main() -> None:  # pragma: no cover - needs a GPU and network
    import torch
    from huggingface_hub import HfApi

    from vi_fakeguard.data import load_article_split

    split = load_article_split()  # reproduction gate
    revision = HfApi().model_info(MODEL).sha
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    per_seed = finetune_seeds(
        split, [FinetuneConfig(seed=s) for s in SEEDS], MODEL, revision, device
    )
    result = result_header(
        split, "m3_transformer", "docs/protocols/m3_baselines.md", revision, FinetuneConfig()
    )
    result |= {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "seeds": per_seed,
        "representative_seed": median_seed(per_seed),
        "summary": {"dev": summary(per_seed, "dev"), "test": summary(per_seed, "test")},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(result["summary"], "representative seed", result["representative_seed"])


if __name__ == "__main__":
    sys.exit(main())
