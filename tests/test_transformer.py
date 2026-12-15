import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


def _load(name):
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_median_seed_and_summary():
    run = _load("run_transformer")
    per_seed = {
        "13": {"dev": {"macro_f1": 0.5}, "test": {"macro_f1": 0.40}},
        "42": {"dev": {"macro_f1": 0.7}, "test": {"macro_f1": 0.45}},
        "87": {"dev": {"macro_f1": 0.6}, "test": {"macro_f1": 0.50}},
    }
    assert run.median_seed(per_seed) == "87"
    assert run.summary(per_seed, "test") == {"mean": 0.45, "min": 0.40, "max": 0.50}


def test_finetune_learns_toy_task_and_keeps_best_epoch():
    torch = pytest.importorskip("torch")
    from vi_fakeguard.transformer import FinetuneConfig, finetune, predict

    vocab = {w: i + 2 for i, w in enumerate(["a", "b", "c", "d", "e", "f"])}

    class Tokenizer:  # word -> id, pad 0, cls 1
        def __call__(self, texts, truncation, max_length, padding, return_tensors):
            ids = [[1] + [vocab[w] for w in t.split()][: max_length - 1] for t in texts]
            width = max(map(len, ids))
            pad = [x + [0] * (width - len(x)) for x in ids]
            mask = [[1] * len(x) + [0] * (width - len(x)) for x in ids]
            return _Batch(input_ids=torch.tensor(pad), attention_mask=torch.tensor(mask))

    class _Batch(dict):
        def to(self, device):
            return _Batch({k: v.to(device) for k, v in self.items()})

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.EmbeddingBag(len(vocab) + 2, 3, mode="sum")

        def forward(self, input_ids, attention_mask):
            weights = attention_mask.float()
            return type("Out", (), {"logits": self.emb(input_ids, per_sample_weights=weights)})

    texts = ["a b", "c d", "e f"] * 10
    labels = [0, 1, 2] * 10
    cfg = FinetuneConfig(epochs=3, lr=0.5, batch_size=4, warmup_share=0.1, seed=1)
    model, history, dev_pred = finetune(
        Model(), Tokenizer(), (texts, labels), (texts[:3], labels[:3]), cfg, torch.device("cpu")
    )
    assert [h["epoch"] for h in history] == [1, 2, 3]
    assert sum(h["selected"] for h in history) == 1
    best = max(history, key=lambda h: h["dev_macro_f1"])
    assert best["selected"] and best["dev_macro_f1"] == 1.0
    assert dev_pred == [0, 1, 2]
    assert predict(model, Tokenizer(), ["c d", "a b"], cfg, torch.device("cpu")) == [1, 0]

    # Deterministic mode: two runs from the same initial weights give identical histories.
    det = FinetuneConfig(epochs=2, lr=0.5, batch_size=4, seed=3, deterministic=True)
    torch.manual_seed(0)
    start = Model().state_dict()
    runs = []
    for _ in range(2):
        m = Model()
        m.load_state_dict(start)
        runs.append(
            finetune(m, Tokenizer(), (texts, labels), (texts, labels), det, torch.device("cpu"))
        )
    assert runs[0][1] == runs[1][1] and runs[0][2] == runs[1][2]
    torch.use_deterministic_algorithms(False)


def test_budget_gate_requires_identical_reruns_and_reports_m3_difference():
    run = _load("run_transformer_budget")
    reference = {"seeds": {"13": {"dev": {"macro_f1": 0.4905}}}}
    a = {"dev": {"macro_f1": 0.5011}, "predictions": {"dev": [0, 1, 2]}}
    same = {"dev": {"macro_f1": 0.5011}, "predictions": {"dev": [0, 1, 2]}}
    other = {"dev": {"macro_f1": 0.4990}, "predictions": {"dev": [0, 1, 1]}}
    gate = run.check_gate(reference, a, same)
    assert gate["passed"] is True and gate["difference_from_m3"] == 0.0106
    assert run.check_gate(reference, a, other)["passed"] is False


def test_seeded_model_makes_initialisation_depend_on_the_seed_only():
    torch = pytest.importorskip("torch")
    from vi_fakeguard.transformer import FinetuneConfig, seeded_model

    cfg = FinetuneConfig(seed=13)
    first = seeded_model(lambda: torch.nn.Linear(4, 3), cfg)
    torch.rand(1000)  # another run consumed random numbers in between
    second = seeded_model(lambda: torch.nn.Linear(4, 3), cfg)
    assert torch.equal(first.weight, second.weight)
    other = seeded_model(lambda: torch.nn.Linear(4, 3), FinetuneConfig(seed=14))
    assert not torch.equal(first.weight, other.weight)
    torch.use_deterministic_algorithms(False)


def test_encode_truncates_only_the_evidence_of_pairs():
    from vi_fakeguard.transformer import FinetuneConfig, encode

    calls = []

    def tokenizer(*args, **kwargs):
        calls.append((args, kwargs))
        return "batch"

    cfg = FinetuneConfig(max_length=256)
    assert encode(tokenizer, [("claim a", "evidence a"), ("claim b", "evidence b")], cfg) == "batch"
    args, kwargs = calls[-1]
    assert args == (["claim a", "claim b"], ["evidence a", "evidence b"])
    assert kwargs["truncation"] == "only_second" and kwargs["max_length"] == 256
    encode(tokenizer, ["claim a"], cfg)
    args, kwargs = calls[-1]
    assert args == (["claim a"],) and kwargs["truncation"] is True
