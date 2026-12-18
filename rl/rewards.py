"""Score a sampled reply and report correctness, calibration and format separately.

A parse failure (None for the stated value) gets the method's format penalty and
no calibration term.
"""

import math
from dataclasses import dataclass

from elicitation import formats, parsing, prompts

EPSILON = 0.001
DOUBT_FORMAT_PENALTY = -3.0   # Rewarding Doubt's value
RLCR_FORMAT_PENALTY = -2.0    # below RLCR's worst valid total (-1); the paper's value not confirmed


@dataclass(frozen=True)
class Reward:
    correctness: float
    calibration: float
    format: float

    @property
    def total(self) -> float:
        return self.correctness + self.calibration + self.format


def rewarding_doubt(confidence: float | None, correct: bool) -> Reward:
    """Log score of the stated confidence in a frozen answer, clipped at EPSILON.

    The paper leaves the scaling unspecified. We map [ln EPSILON, 0] to
    [-1, 1] with R' = 1 + 2R/|ln EPSILON|.
    """
    if confidence is None:
        return Reward(0.0, 0.0, DOUBT_FORMAT_PENALTY)
    p = confidence if correct else 1 - confidence
    log_score = math.log(max(p, EPSILON))
    return Reward(0.0, 1 + 2 * log_score / abs(math.log(EPSILON)), 0.0)


def rewarding_doubt_brier(confidence: float | None, correct: bool) -> Reward:
    """The bounded Brier ablation: -(confidence - correct)^2."""
    if confidence is None:
        return Reward(0.0, 0.0, DOUBT_FORMAT_PENALTY)
    return Reward(0.0, -(confidence - float(correct)) ** 2, 0.0)


def rlcr(correct: bool | None, confidence: float | None, weight: float = 1.0,
         rule: str = "brier") -> Reward:
    """RLCR: 1[correct] minus a proper score of the confidence. "brier" (the paper's):
    weight * (confidence - 1[correct])^2. "log": the log score of the probability given
    to what happened, clipped at EPSILON and divided by |ln EPSILON|, so it too runs
    from 0 (sure and right) to -1 (sure and wrong). None for either part (no readable
    answer or confidence) is a format failure."""
    if correct is None or confidence is None:
        return Reward(0.0, 0.0, RLCR_FORMAT_PENALTY)
    y = float(correct)
    if rule == "log":
        p = confidence if correct else 1 - confidence
        return Reward(y, weight * math.log(max(p, EPSILON)) / abs(math.log(EPSILON)), 0.0)
    return Reward(y, -weight * (confidence - y) ** 2, 0.0)


def rlvr(correct: bool | None) -> Reward:
    """The control: 1[correct], the same format penalty as RLCR."""
    if correct is None:
        return Reward(0.0, 0.0, RLCR_FORMAT_PENALTY)
    return Reward(float(correct), 0.0, 0.0)


def multi_answer(correct: list[bool] | None, confidences: list[float] | None,
                 single_answer: bool = True) -> Reward:
    """Multi-answer RLCR: (number correct) - (1/K) * sum_i (q_i - 1[a_i correct])^2.
    With one correct answer the confidences must sum to at most 1 (else a format
    failure). None (unreadable, duplicate or missing answers) is a format failure."""
    if correct is None or confidences is None or len(correct) != len(confidences):
        return Reward(0.0, 0.0, RLCR_FORMAT_PENALTY)
    if single_answer and sum(confidences) > 1 + 1e-6:
        return Reward(0.0, 0.0, RLCR_FORMAT_PENALTY)
    brier = sum((q - float(c)) ** 2 for q, c in zip(confidences, correct, strict=True))
    return Reward(float(sum(correct)), -brier / len(correct), 0.0)


def verbalized_distribution(probabilities: list[float] | None, outcome: int,
                            scale: str = "per_option") -> Reward:
    """Multi-answer RLCR as RL on a written-out distribution over every option (K =
    the number of options, exactly one correct): the count term is always 1 and the
    reward is 1 - Brier/K ("per_option"), 1 - Brier ("plain"), or 1 - RPS for an
    ordered scale ("rps"). The probabilities must sum to 1 within 0.01."""
    # 0.01 plus a little: written totals of 0.99 and 1.01 add up to just past it in floats.
    if probabilities is None or abs(sum(probabilities) - 1) > 0.01 + 1e-9:
        return Reward(0.0, 0.0, RLCR_FORMAT_PENALTY)
    k = len(probabilities)
    one_hot = [float(i == outcome) for i in range(k)]
    if scale == "rps":
        cumulative = [sum(probabilities[: i + 1]) - sum(one_hot[: i + 1]) for i in range(k - 1)]
        return Reward(1.0, -sum(c * c for c in cumulative), 0.0)
    brier = sum((p - y) ** 2 for p, y in zip(probabilities, one_hot, strict=True))
    return Reward(1.0, -brier / (k if scale == "per_option" else 1), 0.0)


def score(method: str, reply: str, outcome: str, frozen_correct: bool | None = None,
          truncated: bool = False, bins: int | None = None,
          rule: str = "brier") -> tuple[Reward, dict]:
    """The reward for one reply, and what was read from it (for logging): "correct",
    "confidence", "probabilities" (verbal) and "truncated". With bins, Rewarding
    Doubt's confidence must be one of the bins' midpoints, as its prompt asks. rule
    is RLCR's scoring rule for the confidence (rlcr)."""
    reward, read = _score(method, "" if truncated else reply, outcome, frozen_correct, bins, rule)
    return reward, {**read, "truncated": truncated}


def _score(method: str, reply: str, outcome: str, frozen_correct: bool | None,
           bins: int | None, rule: str = "brier") -> tuple[Reward, dict]:
    if method in ("rlcr", "rlvr"):
        parsed = parsing.tags(reply, formats.RLCR_TAGS if method == "rlcr" else formats.RLVR_TAGS)
        answer = parsed["answer"] if parsed else None
        correct = parsing.label_match(answer, outcome) if answer in prompts.levels() else None
        if method == "rlvr":
            return rlvr(correct), {"correct": correct}
        stated = parsing.confidence(parsed["confidence"]) if parsed else None
        return rlcr(correct, stated, rule=rule), {"correct": correct, "confidence": stated}
    if method == "doubt":
        stated = parsing.json_confidence(reply, prompts.NAME)
        if stated is not None and bins and not parsing.is_midpoint(stated, bins):
            stated = None   # 0.72 where 0.05, 0.15, ... was asked for: a format failure
        reward = rewarding_doubt(stated, bool(frozen_correct))
        return reward, {"confidence": stated, "correct": frozen_correct}
    probabilities = parsing.distribution(reply, prompts.NAME, prompts.levels())
    reward = verbalized_distribution(probabilities, int(outcome))
    if reward.format:
        return reward, {"correct": None, "confidence": None, "probabilities": None}
    top = max(range(len(probabilities)), key=probabilities.__getitem__)
    return reward, {"correct": top == int(outcome), "confidence": max(probabilities),
                    "probabilities": probabilities}
