"""M5: check, on a clean machine, that the published model works as the demo uses it.

Downloads the release assets (checksums verified), rebuilds the article split, runs the demo's
code path (Verifier, CPU) on dev, and compares with the dev predictions stored in M4 for E2 seed 42.
Then starts the Streamlit app headless and checks its health endpoint.
Writes ``results/m5_demo_smoke.json``.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from _common import provenance  # noqa: E402
from run_export import cpu_gate  # noqa: E402

OUT = Path("results/m5_demo_smoke.json")
SEED = "42"


def app_health(port: int = 8599, timeout: float = 90.0) -> bool:  # pragma: no cover - process
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "app/streamlit_app.py",
            "--server.headless",
            "true",
            "--server.port",
            str(port),
        ],
    )
    try:
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health") as r:
                    if r.read().strip() == b"ok":
                        return True
            except OSError:
                time.sleep(2)
        return False
    finally:
        proc.terminate()


def main() -> None:  # pragma: no cover - needs network
    from vi_fakeguard.data import load_article_split
    from vi_fakeguard.predict import DEFAULT_TAG, Verifier, download_model

    reference = json.loads(Path("results/m4_evidence.json").read_text(encoding="utf-8"))
    stored = reference["variants"]["E2_retrieved"]["seeds"][SEED]["predictions"]["dev"]
    model_dir = download_model(Path.home() / ".cache" / "vi-fakeguard" / DEFAULT_TAG)
    verifier = Verifier.from_dir(model_dir)
    dev = load_article_split()["dev"]
    start = time.perf_counter()
    evidence = [
        verifier.evidence(c, a) for c, a in zip(dev["Statement"], dev["Context"], strict=True)
    ]
    probs = verifier.probabilities(list(dev["Statement"]), evidence)
    seconds = time.perf_counter() - start
    pred = [max(range(3), key=p.__getitem__) for p in probs]
    result = {
        "experiment": "m5_demo_smoke",
        "protocol": "docs/protocols/m5_export.md",
        "release_tag": DEFAULT_TAG,
        **provenance(),
        "cpu_gate": cpu_gate([int(y) for y in dev["labels"]], stored, pred),
        "cpu_seconds_per_claim": round(seconds / len(pred), 3),
        "streamlit_health": app_health(),
    }
    result["status"] = (
        "complete" if result["cpu_gate"]["passed"] and result["streamlit_health"] else "FAILED"
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))
    if result["status"] != "complete":
        raise SystemExit("demo smoke check failed")


if __name__ == "__main__":
    sys.exit(main())
