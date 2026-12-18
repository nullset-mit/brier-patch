"""The prompts the judge is trained on, built with inspect-proba's own prompt
code, so training sees exactly what HedBench's evaluation asks.

Every prompt is about one pair (an article and a headline) and Reliability's
headline-accuracy question, with its four levels 0-3. The option prompt can
show the levels in any order (inspect-proba itself asks ascending and
descending); the codes A-D follow the order shown.
"""

from functools import cache

from hedbench.rubric_questions import chosen_groups
from inspect_proba.asking.coded_questions import coded_prompt, lettered
from inspect_proba.asking.plain_answer import PLAIN_ANSWER
from inspect_proba.asking.questions import Score, options_of
from inspect_proba.asking.reply_format import reply_prompt
from inspect_proba.methods.p_true.asking import TRUE_ANSWER, true_false_orders
from inspect_proba.methods.stated_confidence.asking import confidence_prompt
from inspect_proba.methods.verbalized.asking import VERBALIZED

GROUP, NAME = "reliability", "headline_accuracy"


@cache
def question() -> Score:
    """Reliability's headline-accuracy question, as HedBench asks it."""
    return chosen_groups(GROUP)[GROUP]["questions"][NAME]


def levels() -> list[str]:
    """The level names, "0" (inaccurate) to "3" (accurate)."""
    return list(options_of(question()))


def state(pair: dict) -> dict:
    """What the judge is shown: the article, then the headline."""
    return {"article": pair["article"], "headline": pair["headline"]}


def option_prompt(pair: dict, order: list[str]) -> tuple[str, dict[str, str]]:
    """The option prompt with the levels in this order, and which level each code stands for."""
    meanings = options_of(question())
    shown = [(level, f"level {level}: {meanings[level]}") for level in order]
    coded = lettered(NAME, question().instructions, shown)
    return coded_prompt(state(pair), coded), {o.code: o.answer for o in coded.options}


def p_true_prompt(pair: dict, proposal: str, true_first: bool) -> tuple[str, str]:
    """The P(True) prompt proposing one level, and the code that means True."""
    coded = true_false_orders(NAME, question(), proposal)[0 if true_first else 1]
    true_code = next(o.code for o in coded.options if o.answer == TRUE_ANSWER)
    return coded_prompt(state(pair), coded), true_code


def verbalized_prompt(pair: dict) -> str:
    """The prompt asking for a probability for each level, as JSON."""
    return reply_prompt(state(pair), {NAME: question()}, VERBALIZED, None)


def answer_prompt(pair: dict) -> str:
    """The plain-answer prompt: the first turn of the stated-confidence method."""
    return reply_prompt(state(pair), {NAME: question()}, PLAIN_ANSWER, None)


def confidence_followup(bins: int | None = None) -> str:
    """The stated-confidence method's second turn: how likely is your answer to be right?
    With bins, the confidence must be one of their midpoints (10: 0.05, ..., 0.95)."""
    return confidence_prompt({NAME: question()}, bins)
