"""The reasoning updates the screen (rl/screen.py) and the pilot (rl/pilot.py) share.

One step trains the answer, and optionally the rationale:

    answer      the readout after each sampled rationale (update), or the direct A-D option
                prompt (direct_update), scored against the pair's level by answer_rule
                (scoring.losses: "thermometer_log" is RIGN, "rps", "log", "brier")
    rationale   None: the answer alone (PRDO, or option SFT); "rps", "rign" or "correct":
                RLOO over each pair's rationales, rewarded by minus the RPS or RIGN of the
                readout after each, or 1 if its most likely level is the pair's, else 0;
                "teacher": next-token loss on a teacher's rationale (traces)

The two gradients are mixed by their norms before clipping (mix_gradients): share is the
rationale's part of the combined norm, which stays the answer gradient's norm, so at 100%
the answer loss still sets the step's size. A pair group with no reasoning signal
(every reward equal) adds nothing; a step with none at all trains the answer alone, or,
at 100%, takes no step.

The policy is credited only with the tokens it sampled (the ids vLLM returned). The
marker the trainer supplies before the answer (readout.MARKER) is read, never reinforced.
"""
import torch
from torch.nn import functional as F

from elicitation import examples, readout
from scoring import losses

REWARDS = ("rps", "rign", "correct")
RATIONALES = (None, *REWARDS, "teacher")
RULES = {"rign": "thermometer_log", "rps": "rps", "log": "log", "brier": "brier"}   # recipe name -> losses rule


def draw(server, tokenizer, heads, n, seed, max_tokens=400):
    """n rationales for each prompt, each (the ids read before the answer: rationale and
    marker; the ids the model sampled, with the closing tag when it wrote one; whether the
    marker was forced)."""
    groups = server.continuations(heads, n, seed, [readout.CLOSE], max_tokens)
    found = []
    for group in groups:
        items = []
        for text, sampled in group:
            answer, forced = readout.answer_after(tokenizer, text)
            items.append((answer, sampled, forced))
        found.append(items)
    return found


def token_losses(model, head, replies):
    """Sum next-token negative log probabilities per reply. Exclude padding."""
    length = max(map(len, replies))
    if not length:
        raise ValueError("empty reasoning target")
    tokens = torch.full((len(replies), length), -100, dtype=torch.long, device=model.device)
    for i, ids in enumerate(replies):
        tokens[i, :len(ids)] = torch.tensor(ids, device=model.device)
    prefix = tokens.new_tensor(head).expand(len(replies), -1)
    inputs = torch.cat([prefix, tokens[:, :-1].clamp_min(0)], dim=1)
    logits = model(input_ids=inputs, use_cache=False, logits_to_keep=length).logits
    nll = F.cross_entropy(logits.float().flatten(0, 1), tokens.flatten(), reduction="none")
    return nll.view_as(tokens).sum(1)


def leave_one_out(values: list[float]) -> list[float]:
    """Each value minus the mean of the others."""
    if len(values) < 2:
        raise ValueError("leave-one-out requires at least two rationales")
    total = sum(values)
    return [x - (total - x) / (len(values) - 1) for x in values]


def rewards(options, y, kind) -> list[float]:
    """Each rationale's reward from the readout after it (options: its four logits)."""
    if kind == "correct":
        return (options.detach().argmax(-1) == y).float().tolist()
    rule = {"rps": "rps", "rign": "thermometer_log"}[kind]
    return [-losses.option_loss(row.detach(), y, rule).item() for row in options]


@torch.no_grad()
def mix_gradients(params, answer, share):
    """Combine batch gradients with the requested ratio before global clipping.

    Keep the sum of component norms equal to the original answer norm. With
    no reasoning signal use the full answer gradient, even in a joint arm.
    """
    reasoning = [p.grad if p.grad is not None else torch.zeros_like(p) for p in params]

    def dot(xs, ys):
        return torch.stack([torch.dot(x.flatten(), y.flatten()) for x, y in zip(xs, ys)]).sum().item()

    a = dot(answer, answer) ** .5
    r = dot(reasoning, reasoning) ** .5
    active = a > 0 and r > 0
    cosine = dot(answer, reasoning) / (a * r) if active else None
    fraction = share if active else 0.
    for p, x, z in zip(params, answer, reasoning):
        p.grad = x
        if active:
            p.grad.mul_(1 - fraction).add_(z, alpha=fraction * a / r)
    return dict(answer_norm=a, reasoning_norm=r, reasoning_share=fraction, cosine=cosine)


def _rationale_step(model, params, optimizer, pending, batch_size, share):
    """Replay the pending rationales, mix with the answer gradient already in .grad, step.
    Returns (mix info, the clipped norm, or None when no step was taken)."""
    answer = [p.grad if p.grad is not None else torch.zeros_like(p) for p in params]
    optimizer.zero_grad(set_to_none=True)
    for head, replies, weights in pending:
        nll = token_losses(model, head, replies)
        (nll.dot(nll.new_tensor(weights)) / batch_size).backward()
    info = mix_gradients(params, answer, share)
    if share == 1 and not info["reasoning_share"]:   # no reasoning signal: no answer step either
        for p in params:
            p.grad = None
        return info, None
    return info, _step(params, optimizer)


def _step(params, optimizer) -> float:
    norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
    optimizer.step()
    return norm.item()


def update(model, params, optimizer, batch, heads, groups, levels_ids, targets, *, answer_rule,
           rationale=None, share=0., traces=None):
    """One step on the readout after sampled rationales. groups: each pair's (answer ids,
    sampled ids, forced) items; traces: the teacher's rationale ids by pair ("teacher")."""
    if rationale not in RATIONALES:
        raise ValueError(f"unknown rationale signal {rationale}")
    optimizer.zero_grad(set_to_none=True)
    pending, values, correct, forced, lengths = [], [], [], [], []
    for pair, head, group in zip(batch, heads, groups, strict=True):
        y = int(targets[pair["id"]])
        options = readout.batch_logits(model, [head + answer for answer, _, _ in group], levels_ids)
        scores = torch.stack([losses.option_loss(row, y, answer_rule) for row in options])
        (scores.mean() / len(batch)).backward()
        values.append(scores.detach().mean())
        correct.append((options.detach().argmax(-1) == y).float().mean())
        forced.extend(missing for _, _, missing in group)
        lengths.extend(len(ids) for _, ids, _ in group)
        if rationale in REWARDS:
            adv = leave_one_out(rewards(options, y, rationale))
            # Only the sampled ids earn credit; an empty rationale has none to credit.
            active = [(ids, a / len(group)) for (_, ids, _), a in zip(group, adv) if a and ids]
            if active:
                replies, weights = zip(*active)
                pending.append((head, replies, weights))
        elif rationale == "teacher" and pair["id"] in traces:
            ids = traces[pair["id"]]
            pending.append((head, [ids], [1 / len(ids)]))
    record = dict(loss=torch.stack(values).mean().item(), accuracy=torch.stack(correct).mean().item(),
                  forced=sum(forced) / len(forced), tokens=sum(lengths) / len(lengths))
    if rationale is None:
        return dict(record, active_groups=0, combined_norm=_step(params, optimizer), reasoning_share=0., cosine=None)
    info, norm = _rationale_step(model, params, optimizer, pending, len(batch), share)
    if norm is None:
        return dict(record, active_groups=0, combined_norm=0., **info)
    return dict(record, active_groups=len(pending), combined_norm=norm, **info)


def direct_update(model, tokenizer, params, optimizer, batch, targets, rng, *, answer_rule,
                  heads=None, traces=None, share=0.):
    """One step on the direct option prompt (A-D in a random order, as option SFT trains);
    with traces, also the teacher's rationale after the reasoning prompt (heads), mixed at
    share, for the pairs that have one."""
    optimizer.zero_grad(set_to_none=True)
    codes = torch.tensor([examples.single_token(tokenizer, c) for c in "ABCD"]).to(model.device)
    values, correct = [], []
    for pair in batch:
        y = targets[pair["id"]]
        ex = examples.option_example(tokenizer, pair, examples.one_hot(y), answer_rule, rng)
        row = readout.batch_logits(model, [ex["input_ids"]], codes)[0]
        loss = losses.option_loss(row, torch.tensor(ex["target"], device=row.device), answer_rule, ex["levels"])
        (loss / len(batch)).backward()
        values.append(loss.item())
        correct.append(float(ex["levels"][row.argmax().item()] == int(y)))
    record = dict(loss=sum(values) / len(values), accuracy=sum(correct) / len(correct))
    if traces is None:
        return dict(record, combined_norm=_step(params, optimizer))
    taught = [(heads[i], traces[i]) for i in (p["id"] for p in batch) if i in traces]
    nlls = []

    def replay():   # the teacher's loss, each trace averaged over its tokens
        for head, ids in taught:
            nll = token_losses(model, head, [ids])[0] / len(ids)
            (nll / len(taught)).backward()
            nlls.append(nll.item())

    answer = [p.grad if p.grad is not None else torch.zeros_like(p) for p in params]
    optimizer.zero_grad(set_to_none=True)
    replay()
    info = mix_gradients(params, answer, share)
    if share == 1 and not info["reasoning_share"]:   # no trace in the batch: no step
        for p in params:
            p.grad = None
        norm = 0.
    else:
        norm = _step(params, optimizer)
    return dict(record, terra_nll=sum(nlls) / len(nlls) if nlls else None, taught=len(taught),
                combined_norm=norm, **info)
