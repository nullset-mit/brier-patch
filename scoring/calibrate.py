"""Temperature scaling with a bias per level: fitted on Jev-labelled pairs, then
used to correct a model's probabilities (the anchor the trained judge is kept
near, and the targets of the text and ConfTuner warm-start SFT).

The untrained model leans hard towards some levels (86% "accurate" through the
option method, 42% "inaccurate" when stated), so neither its raw probabilities
nor a pull back towards them helps; after this correction they carry what it
does know about the pair.
"""

import torch

STEPS = 200
# Bounds, so that nearly separable data cannot send the fit off to infinity:
# temperature within e^±4, biases within ±10.
LOG_T_RANGE, BIAS_RANGE = 4.0, 10.0


def temperature_of(raw: torch.Tensor) -> torch.Tensor:
    return torch.exp(LOG_T_RANGE * torch.tanh(raw))


def bias_of(raw: torch.Tensor) -> torch.Tensor:
    return BIAS_RANGE * torch.tanh(raw)


def fit_correction(log_probs: torch.Tensor, outcomes: torch.Tensor) -> tuple[float, torch.Tensor]:
    """The temperature and level biases (level 0's fixed at 0) minimising log loss
    of softmax(log_probs / T + b) against the outcomes ([pairs, levels], [pairs])."""
    log_t = torch.zeros(1, requires_grad=True)
    rest = torch.zeros(log_probs.shape[1] - 1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t, rest], max_iter=STEPS, line_search_fn="strong_wolfe")
    data = log_probs.detach().float()

    def closure():
        optimizer.zero_grad()
        bias = torch.cat([torch.zeros(1), bias_of(rest)])
        loss = torch.nn.functional.cross_entropy(data / temperature_of(log_t) + bias, outcomes)
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        return float(temperature_of(log_t)), torch.cat([torch.zeros(1), bias_of(rest)])


def apply_correction(log_probs: torch.Tensor, temperature: float, bias: torch.Tensor) -> torch.Tensor:
    """Corrected probabilities ([pairs, levels])."""
    return torch.softmax(log_probs.float() / temperature + bias.to(log_probs.device), dim=-1)


def fit_binary_correction(logits: torch.Tensor, levels: torch.Tensor, truths: torch.Tensor,
                          n_levels: int) -> tuple[float, torch.Tensor]:
    """For P(True): the temperature and a bias per proposed level minimising binary
    log loss of sigmoid(logit / T + b[level]) against whether the level is the outcome."""
    log_t = torch.zeros(1, requires_grad=True)
    bias = torch.zeros(n_levels, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t, bias], max_iter=STEPS, line_search_fn="strong_wolfe")
    data = logits.detach().float()

    def closure():
        optimizer.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            data / temperature_of(log_t) + bias_of(bias)[levels], truths.float())
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        return float(temperature_of(log_t)), bias_of(bias)
