"""Training examples: token ids, and where and against what each is scored.

Every example is a dict with "input_ids" and a "kind":

- "codes": the option prompt; "code_ids" (A-D), "target" (a probability per
  code), "loss" (e.g. "log" or "brier"). Scored at the last position.
- "p_true": a P(True) prompt; "code_ids" (True's code, then False's),
  "target" (the probability True should get), "loss" as above.
- "text": a prompt and reply; "labels" (-100 on the prompt). Ordinary SFT. The
  answer example labels one token only, the level its reply gives.
- "tenths": a prompt and reply holding stated probabilities; "slots", each
  (first-digit position, tenths-digit position, outcome). ConfTuner.
- "bins": a stated-confidence prompt and reply whose value is a bin midpoint
  "0.d5"; "slot" (the bin digit's position, target), "rule" (losses.BINNED_RULES).
  Binned ConfTuner.

Prompts go through the tokenizer's chat template with thinking off, as vLLM
renders them for HedBench's evaluation.
"""

import json
import random

from elicitation import prompts

IGNORED = -100


def chat_text(tokenizer, turns: list[str]) -> str:
    """User and assistant turns alternating, ending ready for the assistant's reply."""
    messages = [{"role": "user" if i % 2 == 0 else "assistant", "content": t}
                for i, t in enumerate(turns)]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)


def token_ids(tokenizer, text: str) -> list[int]:
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def single_token(tokenizer, text: str) -> int:
    """The id of a text that must be one token (a code letter or a digit)."""
    ids = token_ids(tokenizer, text)
    if len(ids) != 1:
        raise ValueError(f"{text!r} is {len(ids)} tokens")
    return ids[0]


def option_example(tokenizer, pair: dict, target: dict[str, float], loss: str,
                   rng: random.Random) -> dict:
    """The option prompt with the levels in a random order; target is per level."""
    order = prompts.levels()
    rng.shuffle(order)
    prompt, level_of_code = prompts.option_prompt(pair, order)
    codes = sorted(level_of_code)
    return {"kind": "codes", "loss": loss, "pair_id": pair["id"],
            "input_ids": token_ids(tokenizer, chat_text(tokenizer, [prompt])),
            "code_ids": [single_token(tokenizer, c) for c in codes],
            "levels": [int(level_of_code[c]) for c in codes],
            "target": [target.get(level_of_code[c], 0.0) for c in codes]}


def p_true_example(tokenizer, pair: dict, target: dict[str, float], loss: str,
                   rng: random.Random) -> dict:
    """One level proposed, True first or second at random; True's target is the level's."""
    proposal = rng.choice(prompts.levels())
    prompt, true_code = prompts.p_true_prompt(pair, proposal, true_first=rng.random() < 0.5)
    false_code = "B" if true_code == "A" else "A"
    return {"kind": "p_true", "loss": loss,
            "input_ids": token_ids(tokenizer, chat_text(tokenizer, [prompt])),
            "code_ids": [single_token(tokenizer, true_code), single_token(tokenizer, false_code)],
            "proposal": int(proposal), "target": target.get(proposal, 0.0)}


def one_hot(level: str) -> dict[str, float]:
    return {level: 1.0}


def reasoning_of(reply: str) -> str:
    """The "reasoning" a JSON reply gave, or "" if it can't be read."""
    try:
        return str(json.loads(reply).get("reasoning", ""))
    except (json.JSONDecodeError, AttributeError):
        return ""


def probability_text(value: float) -> str:
    """A probability as written in replies, two decimals, never "1.00" (see losses.py)."""
    return f"{min(value, 0.99):.2f}"


def summing_to_one(distribution: dict[str, float]) -> dict[str, str]:
    """Each level's probability as two-decimal text, adjusted so they sum to 1.00."""
    cents = {level: round(100 * distribution.get(level, 0.0)) for level in prompts.levels()}
    top = max(cents, key=cents.get)
    cents[top] += 100 - sum(cents.values())
    return {level: f"{c / 100:.2f}" for level, c in cents.items()}


def verbalized_reply(reasoning: str, values: dict[str, str]) -> str:
    """A verbalized reply as compact JSON (vLLM's structured output allows no spaces)."""
    entries = ",".join(f'"{level}":{value}' for level, value in values.items())
    return f'{{"reasoning":{json.dumps(reasoning)},"{prompts.NAME}":{{{entries}}}}}'


def confidence_reply(reasoning: str, value: str) -> str:
    """A stated-confidence reply as compact JSON."""
    return f'{{"reasoning":{json.dumps(reasoning)},"{prompts.NAME}":{value}}}'


def answer_reply(reasoning: str, level: str) -> str:
    """A plain-answer reply as compact JSON."""
    return f'{{"reasoning":{json.dumps(reasoning)},"{prompts.NAME}":"{level}"}}'


def text_example(tokenizer, turns: list[str], reply: str) -> dict:
    """SFT on the reply after these turns."""
    prompt_ids = token_ids(tokenizer, chat_text(tokenizer, turns))
    reply_ids = token_ids(tokenizer, reply + tokenizer.eos_token)
    return {"kind": "text", "input_ids": prompt_ids + reply_ids,
            "labels": [IGNORED] * len(prompt_ids) + reply_ids, "reply_start": len(prompt_ids)}


def answer_example(tokenizer, pair: dict, answer_base: str, level: str) -> dict:
    """The base model's plain-answer reply with this level as its answer. Only the
    token holding the level is scored: the reasoning before it is the base model's."""
    reply = answer_reply(reasoning_of(answer_base), level)
    example = text_example(tokenizer, [prompts.answer_prompt(pair)], reply)
    at = reply.rindex(f'"{level}"') + 1
    offsets = tokenizer(reply + tokenizer.eos_token, add_special_tokens=False,
                        return_offsets_mapping=True)["offset_mapping"]
    scored = example["reply_start"] + next(i for i, (start, end) in enumerate(offsets)
                                           if start <= at < end)
    example["labels"] = [label if position == scored else IGNORED
                         for position, label in enumerate(example["labels"])]
    return example


def verbalized_text_example(tokenizer, pair: dict, base_reply: str,
                            distribution: dict[str, float]) -> dict:
    """C: the base model's verbalized reply, its probabilities replaced by these."""
    reply = verbalized_reply(reasoning_of(base_reply), summing_to_one(distribution))
    return text_example(tokenizer, [prompts.verbalized_prompt(pair)], reply)


def stated_text_example(tokenizer, pair: dict, answer_reply: str, confidence_base: str,
                        confidence: float) -> dict:
    """C: the base model's answer, then its confidence reply with this probability."""
    reply = confidence_reply(reasoning_of(confidence_base), probability_text(confidence))
    turns = [prompts.answer_prompt(pair), answer_reply, prompts.confidence_followup()]
    return text_example(tokenizer, turns, reply)


def slot_positions(tokenizer, prompt_text: str, reply: str, value_starts: list[int]) -> tuple:
    """Token ids of prompt + reply, and for each value (by character offset in the
    reply) the positions of its first digit and of its tenths digit."""
    encoded = tokenizer(prompt_text + reply, add_special_tokens=False, return_offsets_mapping=True)
    starts = {start: index for index, (start, _) in enumerate(encoded["offset_mapping"])}
    positions = []
    for offset in value_starts:
        first = starts[len(prompt_text) + offset]
        tenths = starts[len(prompt_text) + offset + 2]
        positions.append((first, tenths))
    return encoded["input_ids"], positions


def value_offsets(reply: str, keys: list[str], searched: int = 0) -> list[int]:
    """Where each key's value starts in a JSON reply, searching in order from `searched`."""
    offsets = []
    for key in keys:
        searched = reply.index(f'"{key}":', searched) + len(f'"{key}":')
        offsets.append(searched)
    return offsets


def tenths_example(tokenizer, turns: list[str], reply: str, offsets: list[int],
                   outcomes: list[float]) -> dict:
    """D: score the stated probabilities starting at these offsets against their outcomes."""
    prompt_text = chat_text(tokenizer, turns)
    ids, positions = slot_positions(tokenizer, prompt_text, reply, offsets)
    reply_start = len(tokenizer(prompt_text, add_special_tokens=False)["input_ids"])
    return {"kind": "tenths", "input_ids": ids, "reply_start": reply_start,
            "slots": [(f, t, o) for (f, t), o in zip(positions, outcomes, strict=True)]}


def verbalized_conftuner_example(tokenizer, pair: dict, base_reply: str, outcome: str,
                                 base_distribution: dict[str, float]) -> dict:
    """D, verbalized: each level's probability against 1 if it is the outcome, else 0.
    The reply shown is the base model's, its values written "0.dd"."""
    values = {level: probability_text(base_distribution.get(level, 0.0))
              for level in prompts.levels()}
    reply = verbalized_reply(reasoning_of(base_reply), values)
    offsets = value_offsets(reply, prompts.levels(), reply.index(f'"{prompts.NAME}":{{'))
    outcomes = [float(level == outcome) for level in prompts.levels()]
    return tenths_example(tokenizer, [prompts.verbalized_prompt(pair)], reply, offsets, outcomes)


def stated_conftuner_example(tokenizer, pair: dict, answer_reply: str, confidence_base: str,
                             confidence: float, correct: bool) -> dict:
    """D, stated confidence: the confidence in the base model's answer against whether
    that answer is the outcome."""
    reply = confidence_reply(reasoning_of(confidence_base), probability_text(confidence))
    turns = [prompts.answer_prompt(pair), answer_reply, prompts.confidence_followup()]
    return tenths_example(tokenizer, turns, reply, value_offsets(reply, [prompts.NAME]),
                          [float(correct)])


BINS = 10


def bin_text(probability: float) -> str:
    """The midpoint of the tenth of [0, 1] the probability falls in, as written ("0.35")."""
    return f"0.{min(int(probability * BINS), BINS - 1)}5"


def binned_conftuner_example(tokenizer, pair: dict, answer_reply: str, confidence_base: str,
                             probability: float, target: float, rule: str = "brier") -> dict:
    """Show the starting model's confidence bin and score the bin digit against
    whether the model's answer matches the judge's level (1 or 0)."""
    reply = confidence_reply(reasoning_of(confidence_base), bin_text(probability))
    turns = [prompts.answer_prompt(pair), answer_reply, prompts.confidence_followup(BINS)]
    prompt_text = chat_text(tokenizer, turns)
    value = value_offsets(reply, [prompts.NAME])[0]
    encoded = tokenizer(prompt_text + reply, add_special_tokens=False, return_offsets_mapping=True)
    starts = {start: index for index, (start, _) in enumerate(encoded["offset_mapping"])}
    reply_start = len(tokenizer(prompt_text, add_special_tokens=False)["input_ids"])
    return {"kind": "bins", "input_ids": encoded["input_ids"], "reply_start": reply_start,
            "slot": (starts[len(prompt_text) + value + 2], float(target)), "rule": rule}
