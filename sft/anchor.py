"""Keeping the judge near a corrected version of the untrained model.

Training one readout with nothing holding the rest in place let the first round's
models drift into answering one level for everything. The anchor here is a KL
penalty towards the untrained model (the LoRA adapter switched off), but not
its raw probabilities, which lean hard towards some levels: for the option and
P(True) answers, the reference is the untrained model's probabilities after
temperature scaling and a bias per level, fitted on Jev-labelled validation
pairs (calibrate.py). For written replies, every reply token except the stated
probabilities is pulled towards the untrained model as it is.
"""

from dataclasses import dataclass

import torch

from scoring import calibrate


@dataclass
class Anchor:
    """The penalty's weight and the corrections applied to the reference."""

    weight: float
    option: tuple[float, torch.Tensor] | None = None   # temperature, bias per level
    p_true: tuple[float, torch.Tensor] | None = None   # temperature, bias per proposed level

    def codes_reference(self, base_logits: torch.Tensor, example: dict) -> torch.Tensor:
        """The corrected reference distribution over this example's codes."""
        log_p = torch.log_softmax(base_logits[example["code_ids"]].float(), dim=-1)
        if example["kind"] == "codes":
            temperature, bias = self.option
            levels = torch.tensor(example["levels"])
            return torch.softmax(log_p / temperature + bias[levels].to(log_p.device), dim=-1)
        temperature, bias = self.p_true
        logit = (log_p[0] - log_p[1]) / temperature + bias[example["proposal"]].to(log_p.device)
        return torch.stack([torch.sigmoid(logit), 1 - torch.sigmoid(logit)])


def kl(reference: torch.Tensor, model_probabilities: torch.Tensor) -> torch.Tensor:
    """KL(reference || model) between two distributions over the same codes."""
    reference = reference.detach().clamp_min(1e-9)
    return (reference * (reference.log() - model_probabilities.clamp_min(1e-9).log())).sum()


def sequence_kl(model_logits: torch.Tensor, base_logits: torch.Tensor, positions: list[int]) -> torch.Tensor:
    """Mean KL(untrained || model) over the next-token distributions at these positions."""
    if not positions:
        return model_logits.new_zeros(())
    index = torch.tensor(positions, device=model_logits.device)
    base = torch.log_softmax(base_logits[index].float(), dim=-1)
    model = torch.log_softmax(model_logits[index].float(), dim=-1)
    return (base.exp() * (base - model)).sum(-1).mean()


def reply_positions(example: dict) -> list[int]:
    """The positions whose logits predict reply tokens, less those predicting a stated
    probability's digits (which the training targets set)."""
    skipped = {p - 1 for f, t, _ in example.get("slots", []) for p in (f, t)}
    return [p for p in range(example["reply_start"] - 1, len(example["input_ids"]) - 1)
            if p not in skipped]


def fit(model, validation: list[dict]) -> Anchor:
    """The corrections, from the untrained model's answers on Brier-target validation
    examples (whose targets say which level Jev gave). The model must still be untrained."""
    option, p_true = [], []
    device = next(model.parameters()).device
    with torch.no_grad():
        for example in validation:
            logits = model(input_ids=torch.tensor([example["input_ids"]], device=device)).logits[0, -1]
            log_p = torch.log_softmax(logits[example["code_ids"]].float(), dim=-1).cpu()
            (option if example["kind"] == "codes" else p_true).append((example, log_p))
    anchor = Anchor(weight=0.0)
    if option:
        by_level = torch.stack([log_p[torch.argsort(torch.tensor(e["levels"]))] for e, log_p in option])
        outcomes = torch.tensor([e["levels"][int(torch.tensor(e["target"]).argmax())] for e, _ in option])
        anchor.option = calibrate.fit_correction(by_level, outcomes)
    if p_true:
        logits = torch.stack([log_p[0] - log_p[1] for _, log_p in p_true])
        levels = torch.tensor([e["proposal"] for e, _ in p_true])
        truths = torch.tensor([e["target"] > 0.5 for e, _ in p_true])
        anchor.p_true = calibrate.fit_binary_correction(logits, levels, truths, 4)
    return anchor
