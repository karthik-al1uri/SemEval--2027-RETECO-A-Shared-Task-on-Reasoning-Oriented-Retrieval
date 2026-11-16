import numpy as np

from reteco.playground.lora_v2m3 import third_stage, zscore

RUN = {"q1": {"a": 5.0, "b": 4.0, "c": 3.0, "d": 2.0, "e": 1.0}}


def order(run, q="q1"):
    return [d for d, _ in sorted(run[q].items(), key=lambda x: -x[1])]


def test_zscore_constant_is_zero():
    assert np.allclose(zscore(np.array([2.0, 2.0, 2.0])), 0.0)


def test_third_stage_reranks_only_top_k():
    # v2-m3 strongly prefers c; d and e are below K and keep their order even with high scores
    sc = {"q1": ({"a": 0.0, "b": 0.0, "c": 10.0}, 0.1)}
    out = third_stage(RUN, sc, k=3)
    # z(champion) = [1.22, 0, -1.22], z(v2-m3) = [-0.71, -0.71, 1.41]: a 0.26, c 0.10, b -0.35
    assert order(out) == ["a", "c", "b", "d", "e"]


def test_third_stage_equal_weights_tie_keeps_champion_order():
    # v2-m3 reverses the champion exactly: equal-weight z-scores cancel, champion order wins ties
    sc = {"q1": ({"a": 1.0, "b": 2.0, "c": 3.0}, 0.1)}
    assert order(third_stage(RUN, sc, k=3)) == ["a", "b", "c", "d", "e"]


def test_third_stage_without_scores_is_identity():
    assert order(third_stage(RUN, {}, k=3)) == order(RUN)
