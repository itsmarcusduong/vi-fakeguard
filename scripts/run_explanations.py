"""M6: measure the demo's explanations (protocol: docs/protocols/m6_explanations.md).

Downloads the published E2 files, checks the reproduction gate on dev, then measures on dev:
sentence occlusion against the annotated evidence, mismatch hints, the low-confidence warning and
the time per claim. The protocol's rules turn the dev measures into decisions; test is scored once,
afterwards, only for what the decisions show. Writes ``results/m6_explanations.json``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from _common import provenance, rows_block  # noqa: E402

from vi_fakeguard.explain import (  # noqa: E402
    MIN_CLAIMS,
    choose_threshold,
    gold_closer,
    missing_items,
    occlusion,
    warning_stats,
)
from vi_fakeguard.metrics import (  # noqa: E402
    group_bootstrap_mean,
    group_bootstrap_rate_difference,
)

OUT = Path("results/m6_explanations.json")
PROTOCOL = "docs/protocols/m6_explanations.md"
SEED = "42"
TOP_K = 2
SPEED_LIMIT = 2.0
TIMING_CLAIMS = 50
HINT_TYPES = ("numbers", "names")


def predict_rows(verifier, claims, contexts) -> list[dict]:
    """Per claim: retrieved sentences, top-ranked position, probabilities, occlusion, hints."""
    from vi_fakeguard.retrieval import retrieve_sentences

    sents, tops = [], []
    for claim, context in zip(claims, contexts, strict=True):
        s, top = retrieve_sentences(verifier.retriever, claim, context, TOP_K)
        sents.append(s)
        tops.append(top)
    evidence = [" ".join(s) for s in sents]
    full = verifier.probabilities(list(claims), evidence)
    pairs = [i for i, s in enumerate(sents) if len(s) == 2]
    without_first = verifier.probabilities([claims[i] for i in pairs], [sents[i][1] for i in pairs])
    without_second = verifier.probabilities(
        [claims[i] for i in pairs], [sents[i][0] for i in pairs]
    )
    without = {i: [a, b] for i, a, b in zip(pairs, without_first, without_second, strict=True)}
    rows = []
    for i, claim in enumerate(claims):
        rows.append(
            {
                "sentences": sents[i],
                "top": tops[i],
                "evidence": evidence[i],
                "probs": full[i],
                "occ": occlusion(full[i], without.get(i, [])),
                "missing": missing_items(claim, evidence[i]),
            }
        )
    return rows


def _interval(stats: dict, shift: float = 0.0) -> dict:
    out = {k: round(v - shift, 4) if isinstance(v, float) else v for k, v in stats.items()}
    return out


def analyse(rows: list[dict], gold: list[int], gold_evidence: list[str], groups: list) -> dict:
    """Every dev/test measure of the protocol, from per-claim rows (no model calls)."""
    n = len(rows)
    paired = [i for i in range(n) if rows[i]["occ"]["key"] is not None]
    closer = {i: gold_closer(gold_evidence[i], rows[i]["sentences"]) for i in paired}
    informative = [i for i in paired if closer[i] is not None]
    pred = [rows[i]["occ"]["label"] for i in range(n)]

    def agreement(idx: list[int], field: str) -> dict | None:
        if len({groups[i] for i in idx}) < 2:
            return None
        values = [
            float((rows[i]["occ"]["key"] if field == "key" else rows[i]["top"]) == closer[i])
            for i in idx
        ]
        stats = group_bootstrap_mean(values, [groups[i] for i in idx])
        return {
            "agreement": _interval(stats),
            "minus_chance": _interval(stats, 0.5),
            "claims": len(idx),
        }

    correct_idx = [i for i in informative if pred[i] == gold[i]]
    wrong_idx = [i for i in informative if pred[i] != gold[i]]
    occlusion_block = {
        "claims_single_sentence": n - len(paired),
        "claims_informative": len(informative),
        "key_sentence": agreement(informative, "key"),
        "tfidf_top1_reference": agreement(informative, "top"),
        "exploratory_by_prediction": {
            "correct": agreement(correct_idx, "key"),
            "wrong": agreement(wrong_idx, "key"),
        },
        "flip_rate": {
            "remove_key": round(
                sum(rows[i]["occ"]["flips"][rows[i]["occ"]["key"]] for i in paired) / len(paired), 4
            )
            if paired
            else None,
            "remove_other": round(
                sum(rows[i]["occ"]["flips"][1 - rows[i]["occ"]["key"]] for i in paired)
                / len(paired),
                4,
            )
            if paired
            else None,
        },
    }

    not_supported = [int(y != 0) for y in gold]
    hints = {}
    for kind in HINT_TYPES:
        flag = [bool(rows[i]["missing"][kind]) for i in range(n)]
        flagged = sum(flag)
        block = {"claims_flagged": flagged}
        if 0 < flagged < n:
            block["not_supported_difference"] = _interval(
                group_bootstrap_rate_difference(not_supported, flag, groups)
            )
            block["share_not_supported_flagged"] = round(
                sum(y for y, f in zip(not_supported, flag, strict=True) if f) / flagged, 4
            )
            block["share_not_supported_unflagged"] = round(
                sum(y for y, f in zip(not_supported, flag, strict=True) if not f) / (n - flagged), 4
            )
        hints[kind] = block

    max_prob = [max(r["probs"]) for r in rows]
    correct = [p == g for p, g in zip(pred, gold, strict=True)]
    return {
        "claims": n,
        "occlusion": occlusion_block,
        "hints": hints,
        "warning_inputs": {"max_prob": max_prob, "correct": correct},
    }


def decide(dev: dict, seconds_per_claim: float) -> dict:
    """The protocol's decision rules, applied to dev measures only."""
    key = dev["occlusion"]["key_sentence"]
    relied = key is not None and key["minus_chance"]["low"] > 0
    hints = {}
    for kind in HINT_TYPES:
        block = dev["hints"][kind]
        diff = block.get("not_supported_difference")
        hints[kind] = bool(
            diff is not None and diff["low"] > 0 and block["claims_flagged"] >= MIN_CLAIMS
        )
    inputs = dev["warning_inputs"]
    return {
        "occlusion_wording": "relied_on_most" if relied else "changes_verdict_most",
        "show_hints": hints,
        "warning_threshold": choose_threshold(inputs["max_prob"], inputs["correct"]),
        "explain_on_demand": seconds_per_claim > SPEED_LIMIT,
    }


def public(measures: dict, decisions: dict) -> dict:
    """Measures without per-claim inputs, plus warning statistics for the chosen threshold."""
    out = {k: v for k, v in measures.items() if k != "warning_inputs"}
    t = decisions["warning_threshold"]
    inputs = measures["warning_inputs"]
    out["warning"] = (
        {
            k: (round(v, 4) if isinstance(v, float) else v)
            for k, v in warning_stats(inputs["max_prob"], inputs["correct"], t).items()
        }
        if t is not None
        else None
    )
    return out


def report_test(test: dict, decisions: dict) -> dict:
    """Test numbers for what the decisions show, and nothing else."""
    shown = public(test, decisions)
    return {
        "claims": shown["claims"],
        "key_sentence": shown["occlusion"]["key_sentence"],
        "claims_informative": shown["occlusion"]["claims_informative"],
        "hints": {k: shown["hints"][k] for k, on in decisions["show_hints"].items() if on},
        "warning": shown["warning"],
    }


def per_claim_block(rows: list[dict]) -> dict:
    return {
        "key": [r["occ"]["key"] for r in rows],
        "top": [r["top"] for r in rows],
        "drops": [[round(d, 4) for d in r["occ"]["drops"]] for r in rows],
        "pred": [r["occ"]["label"] for r in rows],
        "flag_numbers": [bool(r["missing"]["numbers"]) for r in rows],
        "flag_names": [bool(r["missing"]["names"]) for r in rows],
    }


def write(result: dict) -> None:
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def main() -> None:  # pragma: no cover - needs network and the published model
    from run_export import cpu_gate

    from vi_fakeguard.data import load_article_split
    from vi_fakeguard.predict import DEFAULT_TAG, Verifier, download_model

    reference = json.loads(Path("results/m4_evidence.json").read_text(encoding="utf-8"))
    stored = reference["variants"]["E2_retrieved"]["seeds"][SEED]["predictions"]["dev"]
    model_dir = download_model(Path.home() / ".cache" / "vi-fakeguard" / DEFAULT_TAG)
    verifier = Verifier.from_dir(model_dir)
    split = load_article_split()
    dev, test = split["dev"], split["test"]
    result = {
        "experiment": "m6_explanations",
        "protocol": PROTOCOL,
        "release_tag": DEFAULT_TAG,
        **provenance(),
        "rows": {"dev": rows_block(dev), "test": rows_block(test)},
        "status": "running",
    }

    start = time.perf_counter()
    dev_rows = predict_rows(verifier, list(dev["Statement"]), list(dev["Context"]))
    batched = (time.perf_counter() - start) / len(dev_rows)
    gold_dev = [int(y) for y in dev["labels"]]
    parity = all(
        r["evidence"] == verifier.evidence(c, a)
        for r, c, a in zip(dev_rows, dev["Statement"], dev["Context"], strict=True)
    )
    result["gate"] = {
        "cpu": cpu_gate(gold_dev, stored, [r["occ"]["label"] for r in dev_rows]),
        "retrieval_parity": parity,
    }
    result["gate"]["passed"] = result["gate"]["cpu"]["passed"] and parity
    if not result["gate"]["passed"]:
        result["status"] = "failed_gate"
        write(result)
        raise SystemExit("reproduction gate failed; see results/m6_explanations.json")

    single = []
    for claim, article in list(zip(dev["Statement"], dev["Context"], strict=True))[:TIMING_CLAIMS]:
        t0 = time.perf_counter()
        verifier.explain(claim, article)
        single.append(time.perf_counter() - t0)
    seconds = sum(single) / len(single)
    result["speed"] = {
        "rule": f"explain on demand if single-claim verify + occlusion > {SPEED_LIMIT} s",
        "seconds_per_claim_single": round(seconds, 3),
        "seconds_per_claim_batched": round(batched, 3),
        "timed_claims": len(single),
    }

    dev_measures = analyse(dev_rows, gold_dev, list(dev["Evidence"]), list(dev["group"]))
    decisions = decide(dev_measures, seconds)
    result["dev"] = public(dev_measures, decisions)
    result["decisions"] = decisions
    result["per_claim"] = {"dev": per_claim_block(dev_rows)}
    write(result)

    test_rows = predict_rows(verifier, list(test["Statement"]), list(test["Context"]))
    test_measures = analyse(
        test_rows, [int(y) for y in test["labels"]], list(test["Evidence"]), list(test["group"])
    )
    result["test"] = report_test(test_measures, decisions)
    result["per_claim"]["test"] = per_claim_block(test_rows)
    result["status"] = "complete"
    write(result)
    print(json.dumps({"decisions": decisions, "test": result["test"]}, indent=1))


if __name__ == "__main__":
    main()
