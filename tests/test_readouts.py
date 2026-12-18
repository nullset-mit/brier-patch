"""Scoring conventions for the six-method comparison."""

import numpy as np
import pytest

from analysis.compare_readouts import METHODS, included, metrics, sft_only, winners


def test_english_only_includes_the_whole_training_history():
    assert not included("m_option_b2l__other")
    assert not included("s_option_b2l__O")
    assert not included("s_rl_rlcr__Ocur")
    assert included("s_text_terra__L")
    assert included("s_rl_rlcr__Lcur_nokl")


def test_sft_only_keeps_stacked_sft_and_excludes_both_rl_starts():
    names = ["m_option_b2l__log", "s_text_terra__L", "rl_prdo_rps__ordinal",
             "s_rl_prdo_brier__L", "s_rl_rlcd__base300", "s_rl_rlcr__Lcur_nokl"]
    rows = [{"model": name} for name in names]
    assert sft_only(rows) == rows[:2]


def test_missing_reply_counts_as_uniform_and_incorrect():
    gold = {"a": 0, "b": 3}
    found = {"a": (0, np.array([.7, .1, .1, .1]), 0)}
    scores = metrics(gold, found)
    assert scores["accuracy"] == .5
    assert scores["log_loss"] == pytest.approx(-np.log([.7, .25]).mean())
    assert scores["rps"] == pytest.approx((.3**2 + .2**2 + .1**2 + .25**2 + .5**2 + .75**2) / 2)


def test_accuracy_uses_the_stated_answer_even_when_confidence_is_low():
    found = {"a": (2, np.array([.3, .3, .1, .3]), 2)}
    assert metrics({"a": 2}, found)["accuracy"] == 1
    with pytest.raises(ValueError):
        metrics({"a": 1}, found)


def test_best_checkpoint_is_chosen_separately_for_each_metric():
    rows = [dict(method=m, model=k, log_loss=l, accuracy=a, rps=r)
            for m in METHODS for k, l, a, r in
            [("one", .7, .6, .3), ("two", .9, .7, .4), ("three", .8, .5, .2)]]
    best = winners(rows)
    for m in METHODS:
        assert best[m, "log_loss"]["model"] == "one"
        assert best[m, "accuracy"]["model"] == "two"
        assert best[m, "rps"]["model"] == "three"
