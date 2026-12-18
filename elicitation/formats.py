"""Prompts for sampled replies and rationales.

Prompts are built from inspect-proba's code where the method allows (Rewarding
Doubt: the stated-confidence method's two turns; verbalized multi-answer: the
verbalized prompt), so the model is trained in the format it is evaluated in.
RLCR and the RLVR control use the paper's tags around inspect-proba's rendering
of the article, headline and question.
"""

import random
from dataclasses import dataclass

from inspect_proba.asking.question_text import meaning_lines
from inspect_proba.asking.reply_format import DEFAULT_FRAMING
from inspect_proba.asking.state import render_state

from elicitation import prompts

# The paper's <think> is a special token for Qwen3.5 (its own thinking, switched off
# here), so the reasoning goes in <reasoning> instead; the reply is started with the
# opening tag (PREFILL), as the model otherwise often reasons untagged.
RLCR_TAGS = ["reasoning", "answer", "analysis", "confidence"]
RLVR_TAGS = ["reasoning", "answer"]
PREFILL = "<reasoning>\n"
RLCR_INSTRUCTIONS = (
    "Think step by step, briefly (a few sentences), inside <reasoning></reasoning>. Then give the "
    "level that applies, just its number, inside <answer></answer>. Then, inside <analysis></analysis>, consider how likely "
    "your answer is to be correct, in a sentence or two. Finally give your confidence that your answer is correct, a "
    "number from 0 to 1, inside <confidence></confidence>.")
RLVR_INSTRUCTIONS = (
    "Think step by step, briefly (a few sentences), inside <reasoning></reasoning>. Then give the "
    "level that applies, just its number, inside <answer></answer>.")
# Argue each level, then decide: the levels' order is shuffled per pair (argue_order),
# and the reply is started with the first case so the model keeps to the structure.
ARGUE_INSTRUCTIONS = (
    "Inside <reasoning></reasoning>, first make the strongest honest case for each level in turn, "
    "in this order: {order}. Give each case two or three sentences, starting it with \"The case "
    "for level N:\". Then weigh the cases against each other in a sentence or two. Finally give the "
    "level that applies, just its number, inside <answer></answer>.")


def tagged_prompt(pair: dict, instructions: str) -> str:
    """The article, headline and question as inspect-proba renders them, then the tags asked for."""
    question = prompts.question()
    levels = "\n".join(meaning_lines(question))
    return "\n\n".join([DEFAULT_FRAMING, render_state(prompts.state(pair)),
                        f"Question: {question.instructions}\n{levels}", instructions])


def argue_order(pair: dict) -> list[str]:
    """The levels in the order the argue format takes them: shuffled, fixed per pair."""
    return random.Random(pair["id"]).sample(prompts.levels(), len(prompts.levels()))


@dataclass(frozen=True)
class Turns:
    """A conversation to continue: user and assistant turns, alternating, and the
    start of the reply, written for the model (it is part of the reply scored)."""

    turns: list[str]
    prefill: str = ""


def conversation(method: str, pair: dict, frozen_answer: str | None = None,
                 bins: int | None = None) -> Turns:
    """The method's prompt for one pair (Rewarding Doubt: after the frozen answer, the
    confidence question, asking for a bin midpoint when bins are given)."""
    if method == "rlcr":
        return Turns([tagged_prompt(pair, RLCR_INSTRUCTIONS)], PREFILL)
    if method == "rlvr":
        return Turns([tagged_prompt(pair, RLVR_INSTRUCTIONS)], PREFILL)
    if method == "argue":
        order = argue_order(pair)
        instructions = ARGUE_INSTRUCTIONS.format(order=", ".join(f"level {lv}" for lv in order))
        return Turns([tagged_prompt(pair, instructions)], f"{PREFILL}The case for level {order[0]}:")
    if method == "doubt":
        return Turns([prompts.answer_prompt(pair), frozen_answer,
                      prompts.confidence_followup(bins)])
    return Turns([prompts.verbalized_prompt(pair)])
