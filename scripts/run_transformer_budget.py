"""M3.1: claim-only XLM-R with a larger training budget (protocol m31_transformer_budget.md).

Only the number of epochs changes (4 -> 15); the epoch is still chosen per seed on dev. Before the
new runs, seed 13 is retrained with the M3 configuration and must land within 0.01 dev macro-F1 of
the M3 result (reproduction gate; GPU kernels are not bit-exact). Writes
``results/m31_transformer_budget.json``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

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
GATE_TOLERANCE = 0.01


def check_gate(reference: dict, rerun_dev_f1: float) -> dict:
    """Compare the re-run of the M3 configuration with the committed M3 result."""
    expected = reference["seeds"][str(GATE_SEED)]["dev"]["macro_f1"]
    passed = round(abs(rerun_dev_f1 - expected), 6) <= GATE_TOLERANCE
    return {"seed": GATE_SEED, "expected": expected, "observed": rerun_dev_f1, "passed": passed}


def main() -> None:  # pragma: no cover - needs a GPU and network
    import torch

    from vi_fakeguard.data import load_article_split

    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    split = load_article_split()
    revision = reference["model"]["revision"]  # same weights as M3
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rerun = finetune_seeds(split, [FinetuneConfig(seed=GATE_SEED)], MODEL, revision, device)
    gate = check_gate(reference, rerun[str(GATE_SEED)]["dev"]["macro_f1"])
    cfg = FinetuneConfig(epochs=EPOCHS)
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
    per_seed = finetune_seeds(
        split, [FinetuneConfig(epochs=EPOCHS, seed=s) for s in SEEDS], MODEL, revision, device
    )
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
