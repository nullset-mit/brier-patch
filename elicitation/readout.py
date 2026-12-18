"""Read all four level logits after a rationale, without sampling an answer."""

import torch

from elicitation import examples, formats, prompts

CLOSE = "</reasoning>"
MARKER = "</reasoning>\n<answer>"


def prompt_text(tokenizer, pair: dict, form: str = "rlvr") -> str:
    """The prompt for this pair (RLVR's, or the argue format's), ready for the reply,
    with the reply's prefill."""
    turns = formats.conversation(form, pair)
    return examples.chat_text(tokenizer, turns.turns) + turns.prefill


def rationale_of(text: str) -> tuple[str, bool]:
    """The rationale in a sampled reply (up to the closing tag), and whether the
    marker had to be forced (the reply never closed its reasoning)."""
    if CLOSE in text:
        return text[: text.index(CLOSE)], False
    return text, True


def answer_after(tokenizer, reply: str) -> tuple[list[int], bool]:
    """The tokens read after a sampled reply: its rationale and the marker the trainer
    supplies, and whether the marker was forced. These ids feed the readout only; the
    policy is credited with the tokens it sampled, never with this marker."""
    rationale, forced = rationale_of(reply)
    return examples.token_ids(tokenizer, rationale + MARKER), forced


def level_ids(tokenizer) -> torch.Tensor:
    levels = sorted(prompts.levels(), key=int)
    return torch.tensor([examples.single_token(tokenizer, level) for level in levels])


def inputs(tokenizer, text: str, rationale: str) -> tuple[list[int], int]:
    """The token ids of prompt, rationale and marker, and where the rationale starts."""
    head = examples.token_ids(tokenizer, text)
    return head + examples.token_ids(tokenizer, rationale + MARKER), len(head)


def logits(model, ids: list[int], levels: torch.Tensor):
    """Replay the prefix with gradients. Return the four answer logits and all token logits."""
    logits = model(input_ids=torch.tensor([ids], device=model.device)).logits[0]
    return logits[-1, levels.to(logits.device)].float(), logits


def batch_logits(model, prefixes, levels):
    """One causal batch, padded on the right. Only project the answer positions."""
    device = model.device
    rows = [torch.tensor(ids, device=device) for ids in prefixes]
    inputs = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)
    last = torch.tensor([len(ids) - 1 for ids in rows], device=device)
    logits = model(input_ids=inputs, use_cache=False, logits_to_keep=last).logits
    i = torch.arange(len(rows), device=device)
    return logits[i, i][:, levels].float()


READ_BATCH = 64               # sequences per forward pass when only reading


@torch.no_grad()
def read_after(model, sequences: list[list[int]], ids: torch.Tensor, batch: int = READ_BATCH) -> list[list[float]]:
    """The probabilities over ids after each sequence, in the order given. The sequences
    are read in batches of similar length, so little of each pass is padding."""
    order = sorted(range(len(sequences)), key=lambda i: len(sequences[i]))
    found = [None] * len(sequences)
    for start in range(0, len(order), batch):
        chunk = order[start:start + batch]
        probs = batch_logits(model, [sequences[i] for i in chunk], ids).softmax(-1).tolist()
        for i, p in zip(chunk, probs):
            found[i] = p
    return found


def rationale_end(tokenizer, text: str, rationale: str, ids: list[int]) -> int:
    """Where the rationale's tokens end in ids (prompt, rationale and marker): the tokens
    shared with the prompt and rationale tokenized alone. A token the rationale's end
    shares with the marker (".</") counts as the marker's."""
    alone = examples.token_ids(tokenizer, text) + examples.token_ids(tokenizer, rationale)
    end = 0
    while end < min(len(alone), len(ids)) and alone[end] == ids[end]:
        end += 1
    return end
