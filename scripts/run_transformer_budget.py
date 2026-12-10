"""M3.1: claim-only XLM-R with a larger training budget (protocol m31_transformer_budget.md).

Only the number of epochs changes (4 -> 15); the epoch is still chosen per seed on dev.
Amendment 1: deterministic GPU kernels. The reproduction gate retrains seed 13 with the M3
configuration twice; the two runs must give identical dev predictions. Their difference from the
committed M3 score is reported, not used as a pass/fail.
Writes ``results/m31_transformer_budget.json``.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import replace
from pathlib import Path

# Must be set before CUDA starts for deterministic cuBLAS (Amendment 1).
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

sys.path.insert(0, str(Path(__file__).parent))

from run_transformer import (  # noqa: E402
    MODEL,
    SEEDS,
    finetune_seeds,
    median_seed,
    result_header,
    summary,
)

from vi_fakeguard.transformer import FinetuneConfig  # noqa: E402

OUT = Path("results/m31_transformer_budget.json")
REFERENCE = Path("results/m3_transformer.json")
EPOCHS = 15
GATE_SEED = 13


def check_gate(reference: dict, run_a: dict, run_b: dict) -> dict:
    """Two deterministic re-runs of the M3 configuration must give identical dev predictions."""
    expected = reference["seeds"][str(GATE_SEED)]["dev"]["macro_f1"]
    observed = run_a["dev"]["macro_f1"]
    return {
        "seed": GATE_SEED,
        "rule": "identical dev predictions in two deterministic re-runs (Amendment 1)",
        "passed": run_a["predictions"]["dev"] == run_b["predictions"]["dev"],
        "rerun_dev_macro_f1": [observed, run_b["dev"]["macro_f1"]],
        "m3_dev_macro_f1": expected,
        "difference_from_m3": round(observed - expected, 4),
    }


def main() -> None:  # pragma: no cover - needs a GPU and network
    import torch

    from vi_fakeguard.data import load_article_split

    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    split = load_article_split()
    revision = reference["model"]["revision"]  # same weights as M3
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m3_cfg = FinetuneConfig(seed=GATE_SEED, deterministic=True)
    run_a = finetune_seeds(split, [m3_cfg], MODEL, revision, device)[str(GATE_SEED)]
    run_b = finetune_seeds(split, [m3_cfg], MODEL, revision, device)[str(GATE_SEED)]
    gate = check_gate(reference, run_a, run_b)
    cfg = FinetuneConfig(epochs=EPOCHS, deterministic=True)
    result = result_header(
        split, "m31_transformer_budget", "docs/protocols/m31_transformer_budget.md", revision, cfg
    )
    result["reproduction_gate"] = gate
    result["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if not gate["passed"]:
        result["status"] = "FAILED: reproduction gate"
        OUT.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        raise SystemExit(f"reproduction gate failed: {gate}")
    per_seed = finetune_seeds(split, [replace(cfg, seed=s) for s in SEEDS], MODEL, revision, device)
    result |= {
        "status": "complete",
        "seeds": per_seed,
        "representative_seed": median_seed(per_seed),
        "summary": {"dev": summary(per_seed, "dev"), "test": summary(per_seed, "test")},
    }
    OUT.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(gate, result["summary"], "representative seed", result["representative_seed"])


if __name__ == "__main__":
    sys.exit(main())
