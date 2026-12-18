"""The losses: each scores the model's probabilities at one or two token
positions, never the whole vocabulary's next-token loss (except text SFT).

- Option scores the valid letter probabilities against one observed level.
- P(True) scores one proposed level with binary Brier loss.
- ConfTuner (D): the "tokenized Brier score" of a stated probability. The value
  is written "0.d..." or "1.0...", so its first digit and, after "0.", its
  tenths digit are single tokens; together they give a distribution over the
  eleven values 0.0, 0.1, ..., 1.0, scored against the outcome.
- Binned ConfTuner: the stated probability is one of ten bin midpoints, written
  "0.d5", so the digit d alone gives a distribution over 0.05, 0.15, ..., 0.95
  (one softmax over ten tokens). Its loss is a proper scoring rule's expected
  loss over the bins (BINNED_RULES: Brier, log or spherical), against a target
  that is 0/1 (did the model answer with the judge's level?).
- Rank-weighted log loss (option_b2r): the log loss split along the model's own
  ranking, each step down weighted less (rank_weighted). Its noisy-label
  comparisons: label smoothing, generalized cross-entropy, focal loss.
"""

import torch

TENTHS = torch.linspace(0.0, 1.0, 11)
MIDPOINTS = torch.linspace(0.05, 0.95, 10)


def rps(probabilities: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Ranked probability score in ascending level order, summed over K-1 thresholds.

    For levels 0..3 these are the Brier losses for Y <= 0, Y <= 1 and Y <= 2.
    The last cumulative probability is always one, so we omit it.
    """
    return (probabilities - target).cumsum(0)[:-1].square().sum()


def thermometer_log(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Sum binary log losses for the same ordered thresholds as RPS.

    Compute log P(Y <= k) and log P(Y > k) separately. Subtracting the
    CDF from one would lose tiny upper tails when the CDF rounds to one.
    """
    log_p = logits.log_softmax(0)
    below = log_p.logcumsumexp(0)[:-1]
    above = log_p.flip(0).logcumsumexp(0).flip(0)[1:]
    observed = target.cumsum(0)[:-1]
    return -(observed * below + (1 - observed) * above).sum()


def brier(probabilities: torch.Tensor, outcome: torch.Tensor) -> torch.Tensor:
    """The (multiclass or binary) Brier score against a one-hot outcome or a 0/1 value."""
    return ((probabilities - outcome) ** 2).sum()


def spherical(probabilities: torch.Tensor, outcome: torch.Tensor) -> torch.Tensor:
    """The multiclass spherical score against a one-hot outcome, negated so lower is
    better: -(probability of the outcome) / ||probabilities||."""
    return -(probabilities * outcome).sum() / torch.linalg.vector_norm(probabilities)


PSEUDO_BETA = 0.5


def pseudospherical(probabilities: torch.Tensor, outcome: torch.Tensor,
                    beta: float = PSEUDO_BETA) -> torch.Tensor:
    """The pseudospherical loss against a one-hot outcome, Box-Cox normalised so the
    family runs through the log loss: ((p_y / ||p||_beta)^(beta-1) - 1) / (1 - beta).
    beta 2 is 1 - spherical score; beta -> 1 is the log loss; beta < 1 punishes a
    small probability on the outcome harder than the log loss does. Proper for
    every beta > 0 (checked numerically in the tests)."""
    norm = (probabilities.clamp_min(1e-9) ** beta).sum() ** (1 / beta)
    p_y = ((probabilities * outcome).sum() / norm).clamp_min(1e-9)
    return (p_y ** (beta - 1) - 1) / (1 - beta)


def tenths_distribution(first_digit: torch.Tensor, tenths_digit: torch.Tensor,
                        digit_ids: torch.Tensor) -> torch.Tensor:
    """The distribution over 0.0, 0.1, ..., 1.0 from the logits at the value's first
    digit and at its tenths digit (after "0."). digit_ids are the tokens "0"-"9"."""
    first = torch.softmax(first_digit[digit_ids[:2]].float(), dim=-1)   # "0" or "1"
    tenths = torch.softmax(tenths_digit[digit_ids].float(), dim=-1)     # "0"-"9"
    return torch.cat([first[0] * tenths, first[1:2]])


def tokenized_brier(values: torch.Tensor, outcome: float) -> torch.Tensor:
    """ConfTuner's loss: the expected squared error of a stated probability,
    Σ_k p(k)·(k/10 − outcome)², over the eleven values."""
    return (values * (TENTHS.to(values.device) - outcome) ** 2).sum()


def binned_distribution(digit: torch.Tensor, digit_ids: torch.Tensor) -> torch.Tensor:
    """The distribution over the ten bins 0.05, ..., 0.95 from the logits at the
    value's bin digit (after "0."). digit_ids are the tokens "0"-"9"."""
    return torch.softmax(digit[digit_ids].float(), dim=-1)


def brier_loss(m: torch.Tensor, target: float) -> torch.Tensor:
    """The binary Brier score of probability m against a target in [0, 1]."""
    return (m - target) ** 2


def log_loss(m: torch.Tensor, target: float) -> torch.Tensor:
    """The binary log loss (cross-entropy) of probability m against a target in [0, 1]."""
    return -(target * torch.log(m) + (1 - target) * torch.log(1 - m))


def spherical_loss(m: torch.Tensor, target: float) -> torch.Tensor:
    """The binary spherical score, negated so lower is better: -(probability given to the
    outcome) / ||(m, 1 - m)||, averaged over the target's two outcomes."""
    return -(target * m + (1 - target) * (1 - m)) / torch.sqrt(m ** 2 + (1 - m) ** 2)


BINNED_RULES = {"brier": brier_loss, "log": log_loss, "spherical": spherical_loss}


def binned_loss(bins: torch.Tensor, target: float, rule: str = "brier") -> torch.Tensor:
    """A binned stated probability's expected loss under the rule, Σ_k p(k)·loss(m_k, target)."""
    return (bins * BINNED_RULES[rule](MIDPOINTS.to(bins.device), target)).sum()


def binned_brier(bins: torch.Tensor, outcome: float) -> torch.Tensor:
    """The expected squared error of a binned stated probability, Σ_k p(k)·(m_k − outcome)²."""
    return binned_loss(bins, outcome, "brier")


HALF_LIFE = 1.0
WEIGHT_FLOOR = 1e-4


def rank_weights(n: int, half_life: float, floor: float = WEIGHT_FLOOR) -> torch.Tensor:
    """beta_1..beta_n: floor + (1 - floor) 2^(-(k-1)/half_life), so 1 at rank 1 and
    never below floor."""
    ranks = torch.arange(n, dtype=torch.float32)
    return floor + (1 - floor) * 2.0 ** (-ranks / half_life)


def rank_weighted(probabilities: torch.Tensor, outcome: torch.Tensor,
                  half_life: float = HALF_LIFE) -> torch.Tensor:
    """The rank-weighted log loss against a one-hot outcome. With the codes ranked by
    the model's probabilities and the outcome at rank r,
        -beta_r log p_y - sum_{k<r} (beta_k - beta_{k+1}) log pbar_{>k},
    pbar_{>k} being the mean probability below rank k. It is the expected padded log
    loss over a random cutoff C with P(C >= k) = beta_k (the top C codes scored
    individually, the rest replaced by their mean), so it is strictly proper. Its
    logit gradient is p - t, with
    t = beta_r e_y + sum_{k<r} (beta_k - beta_{k+1}) p restricted below rank k: an
    outcome near the top gets the log loss, one far down mostly moves mass into the
    tail. All betas 1 is the log loss. The ranking is held fixed (no gradient).

    Using the tail's mass instead of its mean gives the same gradient but an improper
    score (a flat forecast in reverse order beats the truth; tests)."""
    order = torch.argsort(probabilities.detach(), descending=True)
    ranked = probabilities[order]
    rank = int((outcome[order] > 0).nonzero()[0])           # 0-based
    beta = rank_weights(len(ranked) + 1, half_life).to(ranked.device)
    below = ranked.flip(0).cumsum(0).flip(0)                 # below[k]: mass at ranks >= k
    steps = torch.arange(rank, device=ranked.device)         # k = 0..rank-1
    mean_below = below[steps + 1] / (len(ranked) - 1 - steps)
    tail = -((beta[steps] - beta[steps + 1]) * torch.log(mean_below.clamp_min(1e-9))).sum()
    return tail - beta[rank] * torch.log(ranked[rank].clamp_min(1e-9))


SMOOTHING = 0.1
GCE_Q = 0.7
FOCAL_GAMMA = 2.0


def smoothed(outcome: torch.Tensor, epsilon: float = SMOOTHING) -> torch.Tensor:
    """Label smoothing: the outcome mixed with the uniform distribution. With ε = 0.1
    and four levels the true level gets 0.925 and each other 0.025, i.e. 7.5% spread
    evenly over the false levels: report it as 7.5% smoothing."""
    return (1 - epsilon) * outcome + epsilon / len(outcome)


def generalized_cross_entropy(probabilities: torch.Tensor, outcome: torch.Tensor,
                              q: float = GCE_Q) -> torch.Tensor:
    """Zhang and Sabuncu's (1 - p_y^q) / q: the log loss as q -> 0, MAE at q = 1;
    robust to label noise, not proper."""
    p_y = (probabilities * outcome).sum().clamp_min(1e-9)
    return (1 - p_y ** q) / q


def focal(probabilities: torch.Tensor, outcome: torch.Tensor,
          gamma: float = FOCAL_GAMMA) -> torch.Tensor:
    """Lin et al.'s focal loss, -(1 - p_y)^gamma log p_y: easy examples count less; not proper."""
    p_y = (probabilities * outcome).sum().clamp_min(1e-9)
    return -((1 - p_y) ** gamma) * torch.log(p_y)


# Both option SFT and post-rationale training use these rules.
ORDINAL_RULES = ("rps", "thermometer_log")
READOUT_RULES = ("log", "brier", *ORDINAL_RULES)
OPTION_LOSSES = {
    "brier": brier,
    "rps": rps,
    "spherical": spherical,
    "pseudospherical": pseudospherical,
    "rank": rank_weighted,
    "rank2": lambda p, y: rank_weighted(p, y, half_life=2.0),
    "gce": generalized_cross_entropy,
    "focal": focal,
}


def option_loss(logits: torch.Tensor, target: torch.Tensor | int, rule: str,
                levels: list[int] | None = None, params: dict | None = None) -> torch.Tensor:
    """Score just the valid next tokens. Target is a code index or a distribution.
    "rps_smooth" and "thermometer_log_smooth" smooth the level distribution first
    (smoothed: 0.925 on the level, 0.025 on each other, "7.5% smoothing") and take the
    thresholds' targets from its cumulative sums.

    The logits and target use the same order. For shuffled letters, levels[i]
    gives the ordinal level of letter i. Digit readouts are already ordered.
    params: the rule's own settings for this run (pseudospherical: {"beta": 2.0}), passed
    with each call, never stored, so one run's exponent cannot reach another's.
    """
    if isinstance(target, int):
        outcome = torch.zeros_like(logits)
        outcome[target] = 1
        target = outcome
    if rule.endswith("_smooth"):   # an ordinal rule against the smoothed level
        rule, target = rule.removesuffix("_smooth"), smoothed(target)
    if rule in ("log", "smooth"):
        # Log-softmax stays differentiable even when softmax would round to zero.
        return torch.nn.functional.cross_entropy(logits, smoothed(target) if rule == "smooth" else target)
    if rule in ORDINAL_RULES and levels is not None:
        order = sorted(range(len(levels)), key=levels.__getitem__)
        logits, target = logits[order], target[order]
    if rule == "thermometer_log":
        return thermometer_log(logits, target)
    return OPTION_LOSSES[rule](logits.softmax(-1), target, **(params or {}))
