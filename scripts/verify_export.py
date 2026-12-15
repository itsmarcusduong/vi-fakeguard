"""Check a downloaded E2 model directory against the committed export result before publishing.

Usage: python scripts/verify_export.py <model_dir> [results/m5_export.json]
Fails unless the export run passed every gate, every file matches its checksum, and the files and
code commit in the directory's manifest equal those recorded in the results file.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from vi_fakeguard.predict import check_manifest  # noqa: E402


def verify(model_dir: Path, result_file: Path) -> str:
    result = json.loads(result_file.read_text(encoding="utf-8"))
    if result.get("status") != "complete":
        raise SystemExit(f"export status is {result.get('status')!r}, not 'complete'")
    manifest = check_manifest(model_dir)
    if manifest["files"] != result["files"]:
        raise SystemExit("files in the model directory differ from the committed export result")
    if manifest["git_commit"] != result["git_commit"]:
        raise SystemExit("manifest and results file come from different code commits")
    return result["git_commit"]


if __name__ == "__main__":
    target = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("results/m5_export.json")
    print(verify(Path(sys.argv[1]), target))
