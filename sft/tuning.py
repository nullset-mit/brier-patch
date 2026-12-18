"""The training knobs beyond the variant (train.py's tuning options), for the
hyperparameter sweep of option_b2: the learning-rate schedule, gradient
clipping, how often validation is checked, and two treatments of the levels'
imbalance (52% of training pairs are level 3).

- Class weights ("sqrt"): each example's loss is weighted by 1/sqrt(its level's
  share), normalised to a mean weight of 1, so a level-0 example counts about
  twice a level-3 one. The model is then calibrated to a reweighted mix.
- Logit adjustment (Menon et al., 2021): log(level share) is added to each
  code's logit inside the training loss, so the model's own scores learn the
  balanced problem. Its raw probabilities therefore over-predict rare levels;
  the per-level bias fitted in the analysis (or adding log shares back) restores
  the training mix.

- Label noise (--label-noise): a share of the pairs gets a wrong level instead of
  Jev's, the same pairs and the same wrong levels every epoch, in training and in
  validation alike (as noisy labels would be): the noisy-label comparison of
  losses.rank_weighted with the noise-robust losses.

All apply to option examples ("codes" with a one-hot target) only.
"""

import math
import random
from dataclasses import dataclass

import torch

from scoring import losses


@dataclass(frozen=True)
class Tuning:
    """train.py's tuning options."""

    eval_every: int = 0             # training examples between validation checks (0: per epoch)
    schedule: str = "constant"      # or "cosine": linear warmup, then cosine decay to 0
    warmup: float = 0.05            # share of optimizer steps spent warming up
    clip: float = 0.0               # gradient norm clip (0: none)
    class_weights: str = "none"     # or "sqrt"
    logit_adjust: bool = False
    label_noise: float = 0.0        # share of pairs given a wrong level


def scheduler(optimizer, tuning: Tuning, steps: int):
    """The learning-rate schedule over this many optimizer steps."""
    if tuning.schedule == "constant":
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    warm = max(1, int(tuning.warmup * steps))

    def factor(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        progress = (step - warm) / max(1, steps - warm)
        return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def level_of(example: dict) -> int | None:
    """An option example's target level (one-hot targets only)."""
    if example.get("kind") != "codes" or max(example["target"]) < 1.0:
        return None
    return example["levels"][example["target"].index(max(example["target"]))]


def level_shares(train: list[dict]) -> dict[int, float]:
    """Each level's share of the option examples' targets."""
    levels = [lv for lv in map(level_of, train) if lv is not None]
    return {lv: levels.count(lv) / len(levels) for lv in sorted(set(levels))}


def noisy(example: dict, rate: float) -> dict:
    """The example with, at this rate, a wrong level as its target: drawn from the
    pair's id, so a pair keeps the same level every epoch whatever its code order."""
    level = level_of(example)
    rng = random.Random(f"label-noise:{example.get('pair_id')}")
    if level is None or rng.random() >= rate:
        return example
    wrong = rng.choice(sorted(lv for lv in example["levels"] if lv != level))
    example["target"] = [1.0 if lv == wrong else 0.0 for lv in example["levels"]]
    return example


def apply(train: list[dict], tuning: Tuning, shares: dict[int, float]) -> list[dict]:
    """The examples with their label noise, class weight and logit offsets, as the
    tuning asks."""
    if tuning.label_noise > 0:
        train = [noisy(example, tuning.label_noise) for example in train]
    if not shares:
        return train
    raw = {lv: 1 / math.sqrt(s) for lv, s in shares.items()}
    mean = sum(raw[lv] * s for lv, s in shares.items())   # E[weight] over the mix
    for example in train:
        level = level_of(example)
        if level is None:
            continue
        if tuning.class_weights == "sqrt":
            example["weight"] = raw.get(level, max(raw.values())) / mean   # unseen: as the rarest
        if tuning.logit_adjust:
            example["logit_offsets"] = [math.log(shares.get(lv, 1e-6)) for lv in example["levels"]]
    return train


def option_metrics(scored: list[tuple[dict, torch.Tensor]]) -> dict:
    """Score the raw option logits in level order, without training offsets."""
    logs, hits, ranks, threshold_logs = [], [], [], []
    for example, logits in scored:
        level = level_of(example)
        if level is None:
            continue
        options = logits[example["code_ids"]].float()
        levels = example["levels"]
        target = levels.index(level)
        logs.append(-options.log_softmax(0)[target].item())
        hits.append(float(int(options.argmax()) == target))
        ranks.append(losses.option_loss(options, target, "rps", levels).item())
        threshold_logs.append(losses.option_loss(options, target, "thermometer_log", levels).item())
    if not logs:
        return {}
    n = len(logs)
    return {"option_log_loss": sum(logs) / n, "option_accuracy": sum(hits) / n,
            "option_rps": sum(ranks) / n, "option_thermometer_log": sum(threshold_logs) / n}
