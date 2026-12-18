"""Tests for sampled-reply rewards and parsing."""

import random

import pytest

from elicitation import parsing
from rl import rewards

GRID = [c / 10 for c in range(11)]


def expected(reward, p: float, q: float) -> float:
    """Expected total when the answer is right with probability p and q is stated."""
    return p * reward(q, True).total + (1 - p) * reward(q, False).total


# Rewarding Doubt

def test_doubt_extremes():
    best, worst = rewards.rewarding_doubt(1.0, True).total, rewards.rewarding_doubt(1.0, False).total
    assert best == rewards.rewarding_doubt(0.0, False).total == pytest.approx(1.0)
    assert worst == rewards.rewarding_doubt(0.0, True).total == pytest.approx(-1.0)
    assert all(worst <= rewards.rewarding_doubt(q, y).total <= best
               for q in GRID for y in (True, False))


@pytest.mark.parametrize("p", [0.1, 0.3, 0.5, 0.7, 0.9])
def test_doubt_expected_reward_peaks_at_the_truth(p):
    assert max(GRID, key=lambda q: expected(rewards.rewarding_doubt, p, q)) == pytest.approx(p)
    assert max(GRID, key=lambda q: expected(rewards.rewarding_doubt_brier, p, q)) == pytest.approx(p)


def test_doubt_format_failure():
    assert rewards.rewarding_doubt(None, True).total == -3
    assert parsing.confidence("about seven", tenths=True) is None


# RLCR

def test_rlcr_corners():
    assert rewards.rlcr(True, 1.0).total == 1
    assert rewards.rlcr(True, 0.0).total == 0
    assert rewards.rlcr(False, 0.0).total == 0
    assert rewards.rlcr(False, 1.0).total == -1


@pytest.mark.parametrize("p", [0.2, 0.5, 0.8])
@pytest.mark.parametrize("weight", [1.0, 1 / 3])
def test_rlcr_expected_reward_peaks_at_the_truth(p, weight):
    def reward(q, y):
        return rewards.rlcr(y, q, weight)

    grid = [q / 100 for q in range(101)]
    assert max(grid, key=lambda q: expected(reward, p, q)) == pytest.approx(p)


@pytest.mark.parametrize("reply", [
    "<answer>2</answer><think>x</think><analysis>a</analysis><confidence>0.4</confidence>",
    "<think>x</think><answer>2</answer><answer>3</answer><analysis>a</analysis>"
    "<confidence>0.4</confidence>",
    "<think>x</think><answer>2</answer><analysis>a</analysis><confidence>1.4</confidence>",
    "<think>x</think><answer>2</answer><analysis>a</analysis><confidence>0.4",
    "<think>x</think><answer>2</answer><analysis>a</analysis><confidence>0.7-0.8</confidence>",
])
def test_rlcr_format_failures(reply):
    parsed = parsing.tags(reply, ["think", "answer", "analysis", "confidence"])
    stated = parsing.confidence(parsed["confidence"]) if parsed else None
    assert rewards.rlcr(True if parsed else None, stated).total == rewards.RLCR_FORMAT_PENALTY


def test_rlcr_reads_a_good_reply():
    reply = "<think>x</think> <answer>2</answer><analysis>a</analysis><confidence>73%</confidence>"
    parsed = parsing.tags(reply, ["think", "answer", "analysis", "confidence"])
    assert parsed["answer"] == "2" and parsing.confidence(parsed["confidence"]) == 0.73


# Multi-answer RLCR

def test_multi_answer_format_failures():
    assert rewards.multi_answer(None, [0.5]).total == rewards.RLCR_FORMAT_PENALTY
    assert rewards.multi_answer([True, False], None).total == rewards.RLCR_FORMAT_PENALTY
    assert rewards.multi_answer([True, False], [0.7, 0.6]).total == rewards.RLCR_FORMAT_PENALTY


def test_multi_answer_with_every_option_is_one_minus_brier_over_k():
    rng = random.Random(0)
    for k in (3, 4, 5):
        q = [rng.random() for _ in range(k)]
        q = [x / sum(q) for x in q]
        truth = rng.randrange(k)
        brier = sum((x - (i == truth)) ** 2 for i, x in enumerate(q))
        assert rewards.multi_answer([i == truth for i in range(k)], q).total == pytest.approx(
            1 - brier / k)
        assert rewards.verbalized_distribution(q, truth).total == pytest.approx(1 - brier / k)


@pytest.mark.parametrize("scale", ["per_option", "plain", "rps"])
def test_verbalized_expected_reward_peaks_at_the_true_distribution(scale):
    rng = random.Random(1)
    for k in (3, 4, 5):
        truth = [rng.random() + 0.1 for _ in range(k)]
        truth = [x / sum(truth) for x in truth]

        def mean_reward(stated):
            return sum(t * rewards.verbalized_distribution(stated, i, scale).total
                       for i, t in enumerate(truth))

        best = mean_reward(truth)
        for _ in range(200):
            other = [max(0.0, x + rng.gauss(0, 0.1)) for x in truth]
            other = [x / sum(other) for x in other]
            assert mean_reward(other) <= best + 1e-12


def test_verbalized_parser():
    good = '{"reasoning":"r","headline_accuracy":{"0":0.1,"1":0.2,"2":0.3,"3":0.4}}'
    assert parsing.distribution(good, "headline_accuracy", list("0123")) == [0.1, 0.2, 0.3, 0.4]
    missing = '{"reasoning":"r","headline_accuracy":{"0":0.5,"1":0.5}}'
    assert parsing.distribution(missing, "headline_accuracy", list("0123")) is None
    assert rewards.verbalized_distribution([0.5, 0.6, 0.0, 0.0], 0).total == rewards.RLCR_FORMAT_PENALTY


# Parsers and graders

@pytest.mark.parametrize(("text", "value"), [
    ("0.73", 0.73), ("73%", 0.73), ("73", 0.73), (" 1 ", 1.0), ("0", 0.0),
    ("0.7-0.8", None), ("0.7 sure", None), ("150", None), ("nan", None), ("-0.2", None)])
def test_confidence_parser(text, value):
    result = parsing.confidence(text)
    assert result == (pytest.approx(value) if value is not None else None)


def test_tenths_scale():
    assert parsing.confidence("7", tenths=True) == 0.7
    assert parsing.confidence("10", tenths=True) == 1.0


def test_label_match():
    assert parsing.label_match(' "2" ', "2")
    assert not parsing.label_match("2", "3")
