"""What grpo.py logs: per step, the rollouts' rewards and validity counted per
attempt (so a truncated or unreadable reply is never silently left out of an
accuracy), what kind of signal each group carried; and the validation score of
a checkpoint (one greedy reply per validation pair).

Per attempt: valid (an answer and, where the method has one, a confidence could
be read), correct (valid and right), truncated (cut off at the token cap;
counted apart from replies that ended but could not be read). On valid replies:
accuracy, and the Brier score of the stated confidence against being right.
"""

from statistics import mean


def _mean(values: list[float]) -> float | None:
    return mean(values) if values else None


def valid(read: dict) -> bool:
    """Could an answer (and a confidence, where there is one) be read?"""
    return read.get("correct") is not None and ("confidence" not in read
                                                or read["confidence"] is not None)


def reply_stats(scored: list[tuple]) -> dict:
    """Rewards, validity and calibration over these (reward, read) pairs."""
    rewards_ = [r for r, _ in scored]
    read = [info for _, info in scored]
    ok = [i for i in read if valid(i)]
    briers = [(i["confidence"] - float(i["correct"])) ** 2 for i in ok
              if i.get("confidence") is not None]
    vectors = {tuple(round(p, 2) for p in i["probabilities"]) for i in ok if i.get("probabilities")}
    return {"reward": _mean([r.total for r in rewards_]),
            "correctness": _mean([r.correctness for r in rewards_]),
            "calibration": _mean([r.calibration for r in rewards_]),
            "valid": _mean([float(valid(i)) for i in read]),
            "correct_per_attempt": _mean([float(valid(i) and bool(i["correct"])) for i in read]),
            "truncated": _mean([float(i.get("truncated", False)) for i in read]),
            "unreadable": _mean([float(not valid(i) and not i.get("truncated")) for i in read]),
            "accuracy_valid": _mean([float(i["correct"]) for i in ok]),
            "brier_valid": _mean(briers),
            "distinct_confidences": len({round(i["confidence"], 2) for i in ok
                                         if i.get("confidence") is not None}),
            "distinct_distributions": len(vectors) if vectors else None}


def group_kind(scored: list[tuple]) -> str:
    """What one prompt's group of rollouts could teach: "constant" (all rewards
    equal: dropped), "format" (some replies unreadable), "mixed" (some right,
    some wrong) or "confidence" (equally right or wrong, differing confidences)."""
    totals = [r.total for r, _ in scored]
    if max(totals) - min(totals) < 1e-9:
        return "constant"
    read = [i for _, i in scored]
    if not all(valid(i) for i in read):
        return "format"
    if len({bool(i["correct"]) for i in read}) > 1:
        return "mixed"
    return "confidence"


def group_stats(kinds: list[str], spreads: list[float]) -> dict:
    """The share of each kind of group, and how big the reward differences were."""
    shares = {f"groups_{k}": kinds.count(k) / len(kinds) for k in
              ("constant", "format", "mixed", "confidence")} if kinds else {}
    return {**shares, "median_abs_advantage": sorted(spreads)[len(spreads) // 2]
            if spreads else None}
