"""Build training examples from one judge level per article/headline pair.

Start with option_b2l (log loss), option_b2 (Brier) or option_b2rps (ordered
thresholds). B2_LOSSES lists the other option losses. p_true_b2 scores a
single proposed level. The unprefixed names also accept m_ (MFHHD) or s_
(a fresh adapter stacked on a merged model) and an optional __run tag.

Answer and confidence experiments use the model's own replies. ConfTuner
scores confidence against whether the answer matches the judge. Text SFT
uses replies from the model or an external reasoner (text_terra).
"""

import random
from pathlib import Path

import torch

from elicitation import examples, prompts
from labels import sources
from scoring import calibrate

LOG_DIRS = {"verbalized": "base_verbalized",
            "stated": "base_stated", "option": "base_option",
            "option_b2": "option_b2_on_pairs", "option_b2k": "option_b2k_on_pairs",
            "stated_b2_binned": "option_b2_stated_binned_on_pairs",
            "stated_binned": "base_stated_binned"}
BINNED_CONFTUNERS = {"conftuner_b": "brier", "conftuner_bl": "log", "conftuner_bs": "spherical"}
ANCHORED = {"option_b2k", "p_true_b2k", "text_b2k", "conftuner_k"}
# The loss of each option variant trained against Jev's level (B2).
B2_LOSSES = {"option_b2l": "log", "option_b2rps": "rps",
             "option_b2tlog": "thermometer_log",
             "option_b2rpss": "rps_smooth", "option_b2tlogs": "thermometer_log_smooth",
             "option_b2s": "spherical", "option_b2p": "pseudospherical",
             "option_b2r": "rank", "option_b2r2": "rank2", "option_b2ls": "smooth",
             "option_b2g": "gce", "option_b2f": "focal"}
VARIANTS = ["option_b2", "p_true_b2", "text_b2",
            "conftuner", "option_b2n", *sorted(ANCHORED), "answer_sft",
            "text_base", "text_b2w", *sorted(BINNED_CONFTUNERS),
            *B2_LOSSES, "text_terra"]
# A variant that starts from another's adapter (with the same prefix) instead of
# the untrained model; train.py finds it beside its own output.
WARM_STARTS = {"text_b2w": "option_b2"} | dict.fromkeys(BINNED_CONFTUNERS, "option_b2")
PREFIXES = ("m_", "s_")
STACKED = "s_"
LEVELS = ["0", "1", "2", "3"]


def plain(variant: str) -> str:
    """Remove the model prefix and any run tag."""
    variant = variant.split("__")[0]   # a sweep's __tag names settings, not a variant
    return next((variant.removeprefix(p) for p in PREFIXES if variant.startswith(p)), variant)


def prefix_of(variant: str) -> str:
    """The model prefix of a round 3 name ("m_", "s_"), or "" for an earlier round's."""
    variant = variant.split("__")[0]
    return variant[: len(variant) - len(plain(variant))]


def log_in(logs: Path, kind: str, prefix: str = "") -> Path:
    """The directory holding the logs of this kind; a trained model's answers on the
    pairs are under its full name (prefix included)."""
    name = LOG_DIRS[kind]
    return logs / (prefix + name if name.endswith("_on_pairs") else name)


def option_targets(variant: str, pairs: list[dict], levels: dict[str, str]) -> list[tuple[dict, dict, str]]:
    """Target selection for the option and P(True) variants: each labelled pair, its
    one-hot target and the variant's loss. Only the observed levels are read."""
    rule = B2_LOSSES.get(variant, "brier")
    return [(pair, examples.one_hot(str(levels[pair["id"]])), rule) for pair in pairs if pair["id"] in levels]


def encode(variant: str, targets: list[tuple[dict, dict, str]], tokenizer, rng: random.Random,
           loss_params: dict | None = None) -> list[dict]:
    """The selected targets as examples: a shuffled option prompt, or one proposed level.
    loss_params go with each example to the loss (losses.option_loss's params)."""
    make = examples.option_example if variant.startswith("option") else examples.p_true_example
    made = [make(tokenizer, pair, target, rule, rng) for pair, target, rule in targets]
    if loss_params:
        for example in made:
            example["loss_params"] = dict(loss_params)
    return made


def token_examples(variant: str, pairs: list[dict], logs: Path | None, tokenizer,
                   rng: random.Random, levels: dict | None = None, loss_params: dict | None = None) -> list[dict]:
    """Score a shuffled option prompt or one proposed level against a hard label: the
    levels given, else training_levels(logs) (levels.json, or Jev's Inspect logs)."""
    levels = sources.training_levels(logs) if levels is None else levels
    return encode(variant, option_targets(variant, pairs, levels), tokenizer, rng, loss_params)


def corrected(distributions: dict[str, dict], outcomes: dict[str, str],
              fitted_on: set[str]) -> dict[str, dict[str, float]]:
    """Every pair's distribution after temperature and level biases fitted on the
    pairs in fitted_on (against Jev's levels)."""
    def log_probs(ids: list[str]) -> torch.Tensor:
        return torch.log(torch.tensor([[distributions[i].get(lv, 0.0) for lv in LEVELS]
                                       for i in ids]).clamp_min(1e-3))

    fit_ids = [i for i in sorted(fitted_on) if i in distributions and i in outcomes]
    temperature, bias = calibrate.fit_correction(
        log_probs(fit_ids), torch.tensor([int(outcomes[i]) for i in fit_ids]))
    ids = sorted(distributions)
    probabilities = calibrate.apply_correction(log_probs(ids), temperature, bias)
    return {i: dict(zip(LEVELS, p.tolist(), strict=True)) for i, p in zip(ids, probabilities)}


def stated_distributions(log: Path) -> dict[str, dict[str, float]]:
    """A stated answer and confidence as a distribution: the rest spread evenly."""
    found = {}
    for pair, stored in sources.answers_by_pair(log).items():
        answer = stored["answers"].get(sources.NAME)
        if answer and answer.get("level") is not None:
            confidence = answer.get("confidence")
            confidence = 0.5 if confidence is None else confidence
            spread = {lv: (1 - confidence) / 3 for lv in LEVELS}
            found[pair] = spread | {str(answer["level"]): confidence}
    return found


def text_examples(pairs: list[dict], logs: Path, tokenizer, verbalized_targets: dict,
                  stated_targets: dict) -> list[dict]:
    """C (and D's warm start): the untrained model's verbalized and stated replies,
    carrying these probabilities. Only the reasoning is kept from verbalized replies."""
    verbalized = sources.replies(log_in(logs, "verbalized"), "reply", answered_only=False)
    stated = sources.replies(log_in(logs, "stated"), "answer_reply", "confidence_reply")
    answered = sources.answered_levels(log_in(logs, "stated"))
    made = []
    for pair in pairs:
        i = pair["id"]
        if i in verbalized_targets and i in verbalized:
            made.append(examples.verbalized_text_example(
                tokenizer, pair, verbalized[i][0], verbalized_targets[i]))
        if i in stated_targets and i in stated:
            made.append(examples.stated_text_example(
                tokenizer, pair, *stated[i], stated_targets[i].get(answered[i], 0.0)))
    return made


def answer_examples(pairs: list[dict], logs: Path, tokenizer) -> list[dict]:
    """The untrained model's plain-answer reply (stated confidence's first turn),
    answering Jev's level instead of its own."""
    outcome = sources.training_levels(logs)
    answers = sources.replies(log_in(logs, "stated"), "answer_reply")
    return [examples.answer_example(tokenizer, pair, answers[pair["id"]][0], outcome[pair["id"]])
            for pair in pairs if pair["id"] in outcome and pair["id"] in answers]


def terra_replies(logs: Path) -> dict[str, dict]:
    """terra_reasoning.py's kept replies, by pair."""
    import json
    return json.loads((logs / "terra_answers.json").read_text())


def terra_examples(pairs: list[dict], logs: Path, tokenizer) -> list[dict]:
    """terra's plain-answer replies (reasoning and level), where its level is Jev's."""
    replies = terra_replies(logs)
    return [examples.text_example(tokenizer, [prompts.answer_prompt(pair)],
                                  examples.answer_reply(replies[pair["id"]]["reasoning"],
                                                        replies[pair["id"]]["level"]))
            for pair in pairs if pair["id"] in replies]


def conftuner_examples(pairs: list[dict], logs: Path, tokenizer, verbalized_p: dict,
                       stated_p: dict) -> list[dict]:
    """D: replies holding these probabilities (shown as the teacher-forced values),
    scored against Jev's level by the tokenized Brier score."""
    outcome = sources.training_levels(logs)
    verbalized = sources.replies(log_in(logs, "verbalized"), "reply")
    stated = sources.replies(log_in(logs, "stated"), "answer_reply", "confidence_reply")
    answered = sources.answered_levels(log_in(logs, "stated"))
    made = []
    for pair in pairs:
        i = pair["id"]
        if i not in outcome:
            continue
        if i in verbalized and i in verbalized_p:
            made.append(examples.verbalized_conftuner_example(
                tokenizer, pair, verbalized[i][0], outcome[i], verbalized_p[i]))
        if i in stated and i in stated_p:
            made.append(examples.stated_conftuner_example(
                tokenizer, pair, *stated[i], stated_p[i].get(answered[i], 0.5),
                answered[i] == outcome[i]))
    return made


def binned_conftuner_examples(pairs: list[dict], logs: Path, tokenizer, prefix: str,
                              variant: str) -> list[dict]:
    """conftuner_b*: option_b2's own stated replies (binned) on the pairs, showing the bin
    of its option probability for the level it answered; target and rule by variant."""
    rule = BINNED_CONFTUNERS[variant]
    outcome = sources.training_levels(logs)
    stacked = prefix == STACKED   # the start model is the base: its own answers
    stated_log = log_in(logs, "stated_binned" if stacked else "stated_b2_binned", prefix)
    stated = sources.replies(stated_log, "answer_reply", "confidence_reply")
    answered = sources.answered_levels(stated_log)
    option = sources.distributions(log_in(logs, "option" if stacked else "option_b2", prefix))
    return [examples.binned_conftuner_example(
                tokenizer, pair, *stated[i], option[i].get(answered[i], 0.0),
                float(answered[i] == outcome[i]), rule)
            for pair in pairs if (i := pair["id"]) in outcome and i in stated and i in option and i in answered]


def corrected_base(logs: Path, validation_ids: set[str]) -> tuple[dict, dict]:
    """The untrained model's verbalized and stated probabilities, corrected."""
    outcome = sources.training_levels(logs)
    return (corrected(sources.distributions(log_in(logs, "verbalized")), outcome, validation_ids),
            corrected(stated_distributions(log_in(logs, "stated")), outcome, validation_ids))


def observed_only(variant: str) -> bool:
    """Does this variant train on the observed levels alone (no teacher or model replies)?"""
    return plain(variant).startswith(("option", "p_true"))


def build(variant: str, pairs: list[dict], logs: Path | None, tokenizer, seed: int,
          validation_ids: set[str], phase: str = "", levels: dict | None = None,
          loss_params: dict | None = None) -> list[dict]:
    """The variant's examples for these pairs (conftuner_k: phase "warm" or "tune").
    levels: the observed levels, so an option or P(True) variant reads no logs at all."""
    rng = random.Random(seed)
    prefix, variant = prefix_of(variant), plain(variant)
    if variant not in VARIANTS:
        raise ValueError(f"unknown training variant: {variant}")
    if variant.startswith(("option", "p_true")):
        base_variant = variant[:-1] if variant in ("option_b2n", "option_b2k", "p_true_b2k") else variant
        return token_examples(base_variant, pairs, logs, tokenizer, rng, levels, loss_params)
    if logs is None:
        raise ValueError(f"{variant} needs --logs: it trains on replies, not just levels")
    if variant == "answer_sft":
        return answer_examples(pairs, logs, tokenizer)
    if variant == "text_terra":
        return terra_examples(pairs, logs, tokenizer)
    if variant in BINNED_CONFTUNERS:
        return binned_conftuner_examples(pairs, logs, tokenizer, prefix, variant)
    outcome = sources.training_levels(logs)
    if variant in ("text_b2", "text_b2w"):
        source = sources.distributions(log_in(logs, "option_b2", prefix))
        return text_examples(pairs, logs, tokenizer, source, source)
    if variant == "text_base":
        source = corrected(sources.distributions(log_in(logs, "option")), outcome, validation_ids)
        return text_examples(pairs, logs, tokenizer, source, source)
    if variant == "text_b2k":
        source = corrected(sources.distributions(log_in(logs, "option_b2k", prefix)), outcome,
                           validation_ids)
        return text_examples(pairs, logs, tokenizer, source, source)
    if variant == "conftuner":
        return conftuner_examples(pairs, logs, tokenizer,
                                  sources.distributions(log_in(logs, "verbalized")),
                                  stated_distributions(log_in(logs, "stated")))
    verbalized_p, stated_p = corrected_base(logs, validation_ids)
    if phase == "warm":
        return text_examples(pairs, logs, tokenizer, verbalized_p, stated_p)
    return conftuner_examples(pairs, logs, tokenizer, verbalized_p, stated_p)
