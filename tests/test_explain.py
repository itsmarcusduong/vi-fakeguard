import importlib.util
import sys
from pathlib import Path

import pytest

from vi_fakeguard.explain import (
    choose_threshold,
    claim_names,
    claim_numbers,
    gold_closer,
    missing_items,
    occlusion,
    warning_stats,
)
from vi_fakeguard.metrics import group_bootstrap_mean, group_bootstrap_rate_difference
from vi_fakeguard.retrieval import fit_vectorizer, retrieve, retrieve_sentences

ROOT = Path(__file__).parents[1]
ARTICLE = (
    "Giá xăng tăng 500 đồng từ chiều nay. Bộ Công Thương cho biết giá dầu thế giới tăng. "
    "Trận đấu tối qua kết thúc với tỉ số 2-1!"
)


def test_occlusion_drops_key_and_flips():
    out = occlusion([0.7, 0.2, 0.1], [[0.6, 0.3, 0.1], [0.2, 0.7, 0.1]])
    assert out["label"] == 0
    assert out["drops"] == pytest.approx([0.1, 0.5])
    assert out["key"] == 1 and out["flips"] == [False, True]
    # tie keeps the earlier sentence; a negative drop is kept as it is
    tie = occlusion([0.5, 0.3, 0.2], [[0.4, 0.3, 0.3], [0.4, 0.4, 0.2]])
    assert tie["key"] == 0
    assert occlusion([0.5, 0.3, 0.2], [[0.6, 0.2, 0.2], [0.7, 0.2, 0.1]])["drops"] == (
        pytest.approx([-0.1, -0.2])
    )
    single = occlusion([0.2, 0.8, 0.0], [])
    assert single["key"] is None and single["label"] == 1 and single["drops"] == []


def test_gold_closer_needs_a_clear_gap():
    sentences = ["giá xăng tăng mạnh", "trận đấu tối qua"]
    assert gold_closer("giá xăng tăng", sentences) == 0
    assert gold_closer("trận đấu", sentences) == 1
    # recall 0.5 vs 0.5: no clear winner
    assert gold_closer("giá đấu", sentences) is None
    assert gold_closer("giá xăng", ["giá xăng"]) is None
    # gap exactly 0.2 counts; just below does not
    assert gold_closer("a b c d e", ["a", "z"], gap=0.2) == 0
    assert gold_closer("a b c d e", ["a", "z"], gap=0.21) is None


def test_numbers_and_names():
    assert claim_numbers("Giá tăng 1.500 đồng, lạm phát 3,5% và 3,5%; 2-1") == [
        "1.500",
        "3,5%",
        "2",
        "1",
    ]
    names = claim_names("Theo Bộ Y tế, Hà Nội có 25 ca. Ông Nguyễn Văn An nói TP Hồ Chí Minh ổn.")
    assert names == ["Bộ Y", "Hà Nội", "Ông Nguyễn Văn An", "TP Hồ Chí Minh"]
    # first token ignored; a comma ends a run; single capitals are not names
    assert claim_names("Hà Nội mưa") == []
    assert claim_names("Ở Hà, Nội Bài mưa") == ["Nội Bài"]
    assert claim_names("trời mưa ở Huế") == []


def test_missing_items_after_normalisation():
    out = missing_items(
        "Ông Nguyễn Văn An nói giá tăng 500 đồng tại Hà Nội và Đà Nẵng",
        "ông nguyễn văn an cho biết, giá tăng 500 đồng ở Hà Nội.",
    )
    assert out == {"numbers": [], "names": ["Đà Nẵng"]}
    # whole tokens only: 50 is not found inside 500; number formats are compared as written
    assert missing_items("tăng 50 đồng", "tăng 500 đồng")["numbers"] == ["50"]
    assert missing_items("tăng 1.500 đồng", "tăng 1500 đồng")["numbers"] == ["1.500"]


def test_choose_threshold_by_hand():
    # 40 claims at 0.42 (10 right), 40 at 0.55 (25 right), 40 at 0.9 (all right)
    max_prob = [0.42] * 40 + [0.55] * 40 + [0.9] * 40
    correct = [True] * 10 + [False] * 30 + [True] * 25 + [False] * 15 + [True] * 40
    # t=0.45, 0.50, 0.55: below = first 40, accuracy 0.25 -> qualifies
    # t=0.60 .. 0.90: below = first 80, accuracy 35/80 = 0.4375 -> qualifies
    assert choose_threshold(max_prob, correct) == 0.9
    # with the middle block mostly right, only t <= 0.55 qualifies
    correct2 = [True] * 10 + [False] * 30 + [True] * 35 + [False] * 5 + [True] * 40
    assert choose_threshold(max_prob, correct2) == 0.55
    assert choose_threshold(max_prob, correct2, min_claims=41) is None
    stats = warning_stats(max_prob, correct2, 0.55)
    assert stats["share_warned"] == pytest.approx(40 / 120)
    assert stats["accuracy_warned"] == 0.25
    assert stats["accuracy_not_warned"] == pytest.approx(75 / 80)


def test_group_bootstrap_mean_and_difference_by_hand():
    values = [1.0, 0.0, 1.0, 1.0]
    out = group_bootstrap_mean(values, ["a", "a", "b", "c"], resamples=500)
    assert out["value"] == 0.75 and 0.0 <= out["low"] <= 0.75 <= out["high"] <= 1.0
    same = group_bootstrap_mean([0.5] * 4, ["a", "b", "c", "d"], resamples=100)
    assert same == {"value": 0.5, "low": 0.5, "high": 0.5}
    with pytest.raises(ValueError):
        group_bootstrap_mean([1.0, 0.0], ["a", "a"])
    # flagged rows: outcomes 1,1,0 -> 2/3; unflagged: 0,0,1 -> 1/3; difference 1/3
    out = group_bootstrap_rate_difference(
        [1, 1, 0, 0, 0, 1], [True, True, True, False, False, False], list("abcdef"), resamples=300
    )
    assert out["delta"] == pytest.approx(1 / 3)
    assert out["low"] <= out["delta"] <= out["high"] and out["resamples_used"] <= 300
    with pytest.raises(ValueError):
        group_bootstrap_rate_difference([1, 0], [True, True], ["a", "b"])


def test_retrieve_sentences_matches_retrieve():
    vec = fit_vectorizer([ARTICLE, ARTICLE])
    claim = "giá dầu thế giới tăng"
    sentences, top = retrieve_sentences(vec, claim, ARTICLE, 2)
    assert " ".join(sentences) == retrieve(vec, claim, ARTICLE, 2)
    assert sentences[top] == "Bộ Công Thương cho biết giá dầu thế giới tăng."
    assert retrieve_sentences(vec, claim, "", 2) == ([], -1)


def _runner():
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "run_explanations", ROOT / "scripts" / "run_explanations.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _row(key_drops, top, probs, numbers=(), sentences=("s a", "s b")):
    full = probs
    label = max(range(3), key=probs.__getitem__)
    without = []
    for d in key_drops:
        p = list(full)
        p[label] -= d
        without.append(p)
    return {
        "sentences": list(sentences),
        "top": top,
        "evidence": " ".join(sentences),
        "probs": full,
        "occ": occlusion(full, without),
        "missing": {"numbers": list(numbers), "names": []},
    }


def test_analyse_and_decide_on_synthetic_rows():
    run = _runner()
    rows, gold, gold_ev, groups = [], [], [], []
    for g in range(40):
        # key sentence = 0 (drop 0.3 vs 0.1); gold evidence matches sentence 0 ("a")
        rows.append(_row([0.3, 0.1], top=1, probs=[0.8, 0.1, 0.1], numbers=["5"] if g % 2 else []))
        gold.append(1 if g % 2 else 0)
        gold_ev.append("s a")
        groups.append(f"art{g}")
    rows.append(_row([], top=0, probs=[0.3, 0.4, 0.3], sentences=("only",)))
    gold.append(1)
    gold_ev.append("only")
    groups.append("art_single")
    dev = run.analyse(rows, gold, gold_ev, groups)
    occ = dev["occlusion"]
    assert occ["claims_single_sentence"] == 1 and occ["claims_informative"] == 40
    assert occ["key_sentence"]["agreement"]["value"] == 1.0
    assert occ["key_sentence"]["minus_chance"]["value"] == 0.5
    assert occ["tfidf_top1_reference"]["agreement"]["value"] == 0.0
    assert occ["flip_rate"] == {"remove_key": 0.0, "remove_other": 0.0}
    hint = dev["hints"]["numbers"]
    assert hint["claims_flagged"] == 20
    # flagged: all gold 1 (not supported); unflagged: 0 of 20 plus the single row (gold 1) -> 1/21
    assert hint["not_supported_difference"]["delta"] == pytest.approx(1 - 1 / 21, abs=1e-4)
    decisions = run.decide(dev, seconds_per_claim=1.0)
    assert decisions["occlusion_wording"] == "relied_on_most"
    # fewer than 30 flagged claims: not shown even though the interval is above 0
    assert decisions["show_hints"] == {"numbers": False, "names": False}
    assert decisions["explain_on_demand"] is False
    assert run.decide(dev, seconds_per_claim=2.5)["explain_on_demand"] is True
    report = run.report_test(dev, decisions)
    assert report["hints"] == {} and "max_prob" not in str(report)


def test_decision_falls_back_when_key_is_no_better_than_chance():
    run = _runner()
    rows, gold, gold_ev, groups = [], [], [], []
    for g in range(40):
        rows.append(_row([0.3, 0.1], top=0, probs=[0.8, 0.1, 0.1]))
        gold.append(0)
        gold_ev.append("s a" if g % 2 else "s b")
        groups.append(f"art{g}")
    dev = run.analyse(rows, gold, gold_ev, groups)
    assert dev["occlusion"]["key_sentence"]["agreement"]["value"] == 0.5
    assert run.decide(dev, 0.5)["occlusion_wording"] == "changes_verdict_most"


def test_verifier_explain_with_a_stub_model():
    torch = pytest.importorskip("torch")
    from vi_fakeguard.predict import Verifier

    class Batch(dict):
        def to(self, device):
            return self

    def tokenizer(first, second, **kwargs):
        flags = [1.0 if "không" in e.lower() else 0.0 for e in second]
        return Batch(flag=torch.tensor(flags))

    class Model(torch.nn.Module):
        def forward(self, flag):
            logits = torch.stack([1 - flag, flag, torch.zeros_like(flag)], dim=-1) * 5
            return type("Out", (), {"logits": logits})

    article = "Mưa lớn kéo dài ở miền Trung. Giá xăng không đổi ở Hà Nội. Đường ngập sâu."
    verifier = Verifier(Model(), tokenizer, fit_vectorizer([article, article]))
    out = verifier.explain("giá xăng không đổi tại Đà Nẵng mưa lớn", article)
    assert out.verdict.label == "Refuted" and len(out.sentences) == 2
    assert out.sentences[out.key] == "Giá xăng không đổi ở Hà Nội."
    assert out.drops[out.key] > 0.5 and out.drops[1 - out.key] == pytest.approx(0.0, abs=1e-6)
    assert out.verdict.evidence == verifier.evidence(
        "giá xăng không đổi tại Đà Nẵng mưa lớn", article
    )
    with pytest.raises(ValueError):
        verifier.explain("", article)


def test_decision_uses_the_interval_not_the_point_estimate():
    run = _runner()
    rows, gold, gold_ev, groups = [], [], [], []
    for g in range(10):
        rows.append(_row([0.3, 0.1], top=0, probs=[0.8, 0.1, 0.1]))
        gold.append(0)
        gold_ev.append("s a" if g < 6 else "s b")
        groups.append(f"art{g}")
    dev = run.analyse(rows, gold, gold_ev, groups)
    key = dev["occlusion"]["key_sentence"]
    assert key["agreement"]["value"] == 0.6 and key["minus_chance"]["low"] <= 0
    assert run.decide(dev, 0.5)["occlusion_wording"] == "changes_verdict_most"
