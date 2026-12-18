"""The A-D option readout: the option prompt in each cyclic order of the levels, and the
level probabilities read from the codes' next-token logits (no sampling).

option_probabilities averages the four orders, as the reasoning screen validates the
SFT arm; option_rows keeps each order apart (rl.pair_features).
"""
from collections import defaultdict

import torch

from elicitation import examples, prompts, readout

ROTATIONS = [prompts.levels()[i:] + prompts.levels()[:i] for i in range(4)]


def option_heads(tokenizer, pair: dict) -> list[tuple[list[int], list[int]]]:
    """The option prompt in each cyclic order: its ids, and the level of codes A-D."""
    found = []
    for order in ROTATIONS:
        prompt, level_of_code = prompts.option_prompt(pair, order)
        found.append((examples.token_ids(tokenizer, examples.chat_text(tokenizer, [prompt])),
                      [int(level_of_code[c]) for c in sorted(level_of_code)]))
    return found


def code_ids(tokenizer) -> torch.Tensor:
    return torch.tensor([examples.single_token(tokenizer, c) for c in "ABCD"])


@torch.no_grad()
def option_probabilities(model, tokenizer, pairs: list[dict], batch: int = readout.READ_BATCH) -> dict[str, list[float]]:
    """Each pair's level probabilities from the option readout, the mean over the four orders."""
    codes = code_ids(tokenizer).to(model.device)
    jobs = [(p["id"], ids, lv) for p in pairs for ids, lv in option_heads(tokenizer, p)]
    jobs.sort(key=lambda job: len(job[1]))
    total = defaultdict(lambda: [0.] * 4)
    for start in range(0, len(jobs), batch):
        chunk = jobs[start:start + batch]
        probs = readout.batch_logits(model, [ids for _, ids, _ in chunk], codes).softmax(-1).tolist()
        for (key, _, lv), row in zip(chunk, probs):
            for code, level in enumerate(lv):
                total[key][level] += row[code] / len(ROTATIONS)
    return dict(total)


@torch.no_grad()
def option_rows(model, tokenizer, pairs: list[dict]) -> dict[str, list[list[float]]]:
    """Each pair's level probabilities in each cyclic order (ROTATIONS)."""
    codes = code_ids(tokenizer).to(model.device)
    heads = [(p["id"], r, ids, lv) for p in pairs for r, (ids, lv) in enumerate(option_heads(tokenizer, p))]
    found = {p["id"]: [None] * len(ROTATIONS) for p in pairs}
    for (key, r, _, lv), row in zip(heads, readout.read_after(model, [ids for _, _, ids, _ in heads], codes)):
        levels = [0.] * 4
        for code, level in enumerate(lv):
            levels[level] = row[code]
        found[key][r] = levels
    return found
