import importlib.util
import json
import sys
from pathlib import Path

import pytest

from vi_fakeguard.predict import LABEL_NAMES, Verifier, check_manifest, sha256
from vi_fakeguard.retrieval import fit_vectorizer, vectorizer_from_dict, vectorizer_to_dict

ROOT = Path(__file__).parents[1]
ARTICLES = [
    "Giá xăng tăng 500 đồng từ chiều nay. Bộ Công Thương cho biết giá dầu thế giới tăng. "
    "Trận đấu tối qua kết thúc với tỉ số 2-1!",
    "Mưa lớn kéo dài ở miền Trung. Nhiều tuyến đường bị ngập sâu. Giá xăng không đổi.",
]


def test_vectorizer_round_trip_gives_identical_features():
    fitted = fit_vectorizer(ARTICLES * 2)
    rebuilt = vectorizer_from_dict(json.loads(json.dumps(vectorizer_to_dict(fitted))))
    texts = ["giá xăng tăng", "mưa lớn ở miền trung", "không có từ nào"]
    assert (fitted.transform(texts) != rebuilt.transform(texts)).nnz == 0


def test_check_manifest_detects_changed_and_missing_files(tmp_path):
    (tmp_path / "a.bin").write_bytes(b"weights")
    manifest = {"files": {"a.bin": {"sha256": sha256(tmp_path / "a.bin"), "bytes": 7}}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    assert check_manifest(tmp_path) == manifest
    (tmp_path / "a.bin").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        check_manifest(tmp_path)
    (tmp_path / "a.bin").unlink()
    with pytest.raises(FileNotFoundError):
        check_manifest(tmp_path)


def test_verifier_returns_label_probabilities_and_evidence():
    torch = pytest.importorskip("torch")

    class Batch(dict):
        def to(self, device):
            return self

    def tokenizer(first, second, **kwargs):
        # class 1 (Refuted) when the evidence contains "không", else class 0
        flags = [1.0 if "không" in e.lower() else 0.0 for e in second]
        return Batch(flag=torch.tensor(flags))

    class Model(torch.nn.Module):
        def forward(self, flag):
            logits = torch.stack([1 - flag, flag, torch.zeros_like(flag)], dim=-1) * 5
            return type("Out", (), {"logits": logits})

    verifier = Verifier(Model(), tokenizer, fit_vectorizer(ARTICLES * 2))
    verdict = verifier.verify("giá xăng không đổi", ARTICLES[1])
    assert verdict.label == "Refuted" and "Giá xăng không đổi." in verdict.evidence
    assert set(verdict.probabilities) == set(LABEL_NAMES)
    assert sum(verdict.probabilities.values()) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        verifier.verify("  ", ARTICLES[0])


def _export():
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("run_export", ROOT / "scripts" / "run_export.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cpu_gate_thresholds():
    run = _export()
    gold = [0, 1, 2] * 1000
    same = run.cpu_gate(gold, gold, list(gold))
    assert same["passed"] and same["agreement"] == 1.0

    def flip(n):
        return [(y + 1) % 3 if i < n else y for i, y in enumerate(gold)]

    assert run.cpu_gate(gold, gold, flip(10))["passed"] is True  # 99.7% agreement, F1 -0.003
    twenty = run.cpu_gate(gold, gold, flip(20))  # 99.3% agreement but F1 -0.007
    assert twenty["agreement"] >= run.MIN_CPU_AGREEMENT and twenty["passed"] is False
    assert run.cpu_gate(gold, gold, flip(40))["passed"] is False
    with pytest.raises(ValueError):
        run.agreement([], [])


def _verify():
    spec = importlib.util.spec_from_file_location(
        "verify_export", ROOT / "scripts" / "verify_export.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_verify_export_accepts_matching_files_only(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "w.bin").write_bytes(b"weights")
    files = {"w.bin": {"sha256": sha256(model / "w.bin"), "bytes": 7}}
    (model / "manifest.json").write_text(json.dumps({"files": files, "git_commit": "abc"}))
    result = tmp_path / "r.json"
    result.write_text(json.dumps({"status": "complete", "files": files, "git_commit": "abc"}))
    verify = _verify().verify
    assert verify(model, result) == "abc"
    result.write_text(json.dumps({"status": "FAILED: parity", "files": files, "git_commit": "abc"}))
    with pytest.raises(SystemExit):
        verify(model, result)
    result.write_text(json.dumps({"status": "complete", "files": files, "git_commit": "def"}))
    with pytest.raises(SystemExit):
        verify(model, result)
