import pytest

from vi_fakeguard.metrics import accuracy, macro_f1, paired_group_bootstrap, per_label_f1

GOLD = [0, 0, 0, 1, 1, 2]
PRED = [0, 0, 1, 1, 0, 0]
# label 0: tp=2, fp=2, fn=1 -> 4/7; label 1: tp=1, fp=1, fn=1 -> 1/2; label 2: never predicted -> 0
EXPECTED_F1 = (4 / 7 + 1 / 2 + 0) / 3


def test_accuracy_matches_hand_count():
    assert accuracy(GOLD, PRED) == pytest.approx(3 / 6)


def test_macro_f1_matches_hand_calculation():
    assert macro_f1(GOLD, PRED, labels=[0, 1, 2]) == pytest.approx(EXPECTED_F1)


def test_absent_label_lowers_macro_f1():
    assert macro_f1([0, 1], [0, 1], labels=[0, 1, 2]) == pytest.approx(2 / 3)


@pytest.mark.parametrize(
    ("gold", "pred", "labels"),
    [([0], [0, 1], [0, 1]), ([], [], [0]), ([0], [5], [0, 1]), ([0], [0], [])],
)
def test_bad_input_raises(gold, pred, labels):
    with pytest.raises(ValueError):
        macro_f1(gold, pred, labels)


def test_identical_systems_have_zero_interval():
    out = paired_group_bootstrap(GOLD, PRED, PRED, "aabbcc", [0, 1, 2], resamples=200)
    assert out == {"delta": 0.0, "low": 0.0, "high": 0.0}


def test_better_system_has_positive_delta_and_is_reproducible():
    gold = [0, 1, 2] * 10
    worse = [0, 0, 0] * 10
    groups = [i // 3 for i in range(30)]
    first = paired_group_bootstrap(gold, worse, gold, groups, [0, 1, 2], resamples=200)
    assert first["delta"] == pytest.approx(1 - 1 / 6)
    assert 0 < first["low"] <= first["delta"] <= first["high"]
    assert first == paired_group_bootstrap(gold, worse, gold, groups, [0, 1, 2], resamples=200)


def test_groups_are_resampled_whole():
    # b is right on one article and wrong on the other. Resampling single claims would give many
    # intermediate deltas; resampling the two articles can only give -0.5, 0 or +0.5.
    gold = [0] * 20
    pred_a = [0] * 10 + [1] * 10
    pred_b = [1] * 10 + [0] * 10
    out = paired_group_bootstrap(gold, pred_a, pred_b, [0] * 10 + [1] * 10, [0, 1], resamples=500)
    assert out["delta"] == 0.0
    assert (out["low"], out["high"]) == (-0.5, 0.5)


def test_single_group_raises():
    with pytest.raises(ValueError, match="two groups"):
        paired_group_bootstrap([0, 1], [0, 1], [0, 1], [7, 7], [0, 1])


def test_per_label_f1_matches_hand_calculation():
    assert per_label_f1(GOLD, PRED, [0, 1, 2]) == pytest.approx([4 / 7, 1 / 2, 0.0])
