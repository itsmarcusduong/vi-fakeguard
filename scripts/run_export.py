"""M5: re-train E2 (seed 42), save it, and prove the saved files give the same predictions.

Protocol: docs/protocols/m5_export.md. Writes the model directory to ``/kaggle/working/model_e2``
(or ``EXPORT_DIR``) and ``results/m5_export.json`` with the gates and file checksums.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic cuBLAS
sys.path.insert(0, str(Path(__file__).parent))

from _common import scores  # noqa: E402
from run_evidence import PAIR_CFG, add_retrieved, pairs  # noqa: E402
from run_transformer import MODEL, result_header  # noqa: E402

from vi_fakeguard.metrics import macro_f1  # noqa: E402
from vi_fakeguard.predict import LABEL_NAMES, sha256  # noqa: E402
from vi_fakeguard.retrieval import fit_vectorizer, vectorizer_to_dict  # noqa: E402

OUT = Path("results/m5_export.json")
REFERENCE = Path("results/m4_evidence.json")
EXPORT_DIR = Path(os.environ.get("EXPORT_DIR", "/kaggle/working/model_e2"))
SEED = 42  # E2's representative (median-dev) seed in M4
MIN_CPU_AGREEMENT = 0.99
MAX_CPU_F1_DIFF = 0.005


def agreement(a: list[int], b: list[int]) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("prediction lists must be non-empty and equal in length")
    return sum(x == y for x, y in zip(a, b, strict=True)) / len(a)


def cpu_gate(gold: list[int], stored: list[int], cpu: list[int]) -> dict:
    agree = agreement(stored, cpu)
    diff = abs(macro_f1(gold, cpu, (0, 1, 2)) - macro_f1(gold, stored, (0, 1, 2)))
    return {
        "rule": f"agreement >= {MIN_CPU_AGREEMENT} and |macro-F1 difference| <= {MAX_CPU_F1_DIFF}",
        "agreement": round(agree, 4),
        "macro_f1_difference": round(diff, 4),
        "passed": agree >= MIN_CPU_AGREEMENT and diff <= MAX_CPU_F1_DIFF,
    }


def main() -> None:  # pragma: no cover - needs a GPU and network
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from vi_fakeguard.data import load_article_split
    from vi_fakeguard.predict import Verifier
    from vi_fakeguard.transformer import finetune, predict, seeded_model

    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    stored = reference["variants"]["E2_retrieved"]["seeds"][str(SEED)]["predictions"]
    revision = reference["model"]["revision"]
    split = load_article_split()
    add_retrieved(split)
    build = pairs("Retrieved")
    cfg = replace(PAIR_CFG, seed=SEED)
    device = torch.device("cuda")
    result = result_header(split, "m5_export", "docs/protocols/m5_export.md", revision, cfg)
    result["gpu"] = torch.cuda.get_device_name(0)
    OUT.parent.mkdir(parents=True, exist_ok=True)

    def save(status: str) -> None:
        result["status"] = status
        OUT.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=revision)
    model = seeded_model(
        lambda: AutoModelForSequenceClassification.from_pretrained(
            MODEL, revision=revision, num_labels=3, attn_implementation="eager"
        ),
        cfg,
    )
    train, dev = split["train"], split["dev"]
    model, history, dev_pred = finetune(
        model,
        tokenizer,
        (build(train), [int(y) for y in train["labels"]]),
        (build(dev), [int(y) for y in dev["labels"]]),
        cfg,
        device,
    )
    result["history"] = history
    result["retrain_gate"] = {
        "rule": "E2 seed 42 re-trained gives exactly the dev predictions stored in M4",
        "passed": dev_pred == stored["dev"],
        "dev": scores(dev["labels"], dev_pred),
    }
    if not result["retrain_gate"]["passed"]:
        save("FAILED: retrain gate")
        raise SystemExit(f"retrain gate failed: {result['retrain_gate']}")

    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    model.config.id2label = dict(enumerate(LABEL_NAMES))
    model.config.label2id = {name: i for i, name in enumerate(LABEL_NAMES)}
    model.save_pretrained(EXPORT_DIR, safe_serialization=True)
    tokenizer.save_pretrained(EXPORT_DIR)
    retriever = fit_vectorizer(train["Context"])  # same fit as add_retrieved
    (EXPORT_DIR / "retriever.json").write_text(
        json.dumps(vectorizer_to_dict(retriever)), encoding="utf-8"
    )

    reloaded = AutoModelForSequenceClassification.from_pretrained(
        EXPORT_DIR, attn_implementation="eager"
    )
    result["reload_gate"] = {
        "rule": "the saved model, reloaded on GPU, gives exactly the stored dev predictions",
        "passed": predict(reloaded.to(device), tokenizer, build(dev), cfg, device) == stored["dev"],
    }
    del reloaded
    files = {
        p.name: {"sha256": sha256(p), "bytes": p.stat().st_size}
        for p in sorted(EXPORT_DIR.iterdir())
        if p.is_file() and p.name != "manifest.json"
    }
    manifest = {
        "system": "E2 (ADR-0005)",
        "base_model": {"name": MODEL, "revision": revision},
        "seed": SEED,
        "max_length": cfg.max_length,
        "labels": list(LABEL_NAMES),
        "git_commit": result["git_commit"],
        "files": files,
    }
    (EXPORT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")

    verifier = Verifier.from_dir(EXPORT_DIR, device="cpu")  # the demo's code path
    evidence = [
        verifier.evidence(c, a) for c, a in zip(dev["Statement"], dev["Context"], strict=True)
    ]
    result["retrieval_parity"] = evidence == list(dev["Retrieved"])
    probs = verifier.probabilities(list(dev["Statement"]), evidence)
    cpu_pred = [max(range(3), key=p.__getitem__) for p in probs]
    result["cpu_gate"] = cpu_gate([int(y) for y in dev["labels"]], stored["dev"], cpu_pred)
    result["files"] = files
    passed = all(
        (result["reload_gate"]["passed"], result["retrieval_parity"], result["cpu_gate"]["passed"])
    )
    save("complete" if passed else "FAILED: parity")
    if not passed:
        raise SystemExit("parity gate failed")
    print(json.dumps({k: result[k] for k in ("retrain_gate", "reload_gate", "cpu_gate")}))


if __name__ == "__main__":
    sys.exit(main())
