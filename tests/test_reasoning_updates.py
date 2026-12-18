"""The shared reasoning updates (rl/reasoning.py) against a record of the pilot's and the
screen's own updates, taken before their code moved (tests/data/reasoning_updates.json).

The record holds a fixed batch of two pairs, four recorded rationale draws each (one
never closes its reasoning, one is empty), and what each update did on the tiny Qwen
(JUDGE_TINY_MODEL), float32 on the CPU: its logged values, and a fingerprint of every
LoRA matrix after the optimizer step. The same inputs must give the same step.
"""
import json
import os
import random
from pathlib import Path

import pytest
import torch

from elicitation import examples, option_readout, readout
from model.lora import load
from rl import reasoning
from scoring import losses

GOLDEN = json.loads((Path(__file__).with_name("data") / "reasoning_updates.json").read_text())
TINY = os.environ.get("JUDGE_TINY_MODEL")
needs_tiny = pytest.mark.skipif(not TINY, reason="needs tiny Qwen (JUDGE_TINY_MODEL)")
PAIRS, TARGETS = GOLDEN["pairs"], GOLDEN["targets"]
RIGN = "thermometer_log"


def fresh():
    """The recorded start: a fixed LoRA initialization with nonzero B matrices."""
    torch.manual_seed(1234)
    model, tok = load(TINY, "cpu")
    model.eval()
    with torch.no_grad():
        g = torch.Generator().manual_seed(7)
        for n, p in model.named_parameters():
            if p.requires_grad and "lora_B" in n:
                p.copy_(torch.randn(p.shape, generator=g) * 0.02)
    params = [p for p in model.parameters() if p.requires_grad]
    return model, tok, params, torch.optim.AdamW(params, lr=1e-3)


def fingerprint(params):
    out = []
    for p in params:
        w = torch.linspace(-1, 1, p.numel(), dtype=torch.float64).view_as(p)
        out.append([p.double().sum().item(), (p.double() * w).sum().item(), p.double().abs().sum().item()])
    return out


def same(case, record, params, rename=None):
    want = GOLDEN["cases"][case]
    got = dict(record)
    for old, new in (rename or {}).items():
        got[old] = got.pop(new)
    for key, value in want["record"].items():
        assert got[key] == (value if value is None else pytest.approx(value, rel=1e-5, abs=1e-7)), (case, key)
    assert sum(fingerprint(params), []) == pytest.approx(sum(want["params"], []), rel=1e-5, abs=1e-8), case


def groups():
    return [[tuple(item) for item in g] for g in GOLDEN["groups"]]


def traces(tok):
    return {k: examples.token_ids(tok, t + readout.CLOSE) for k, t in GOLDEN["terra"].items()}


def test_advantages_match_both_trainers():
    options = torch.tensor([[4., 1., 2., 1.], [5., 0., 0., 2.], [1., 2., 0., 3.], [0., 0., 0., 0.]])
    a = GOLDEN["advantages"]
    assert reasoning.leave_one_out(reasoning.rewards(options, 0, "rps")) == pytest.approx(a["pilot_rps"])
    assert reasoning.leave_one_out(reasoning.rewards(options, 0, "correct")) == pytest.approx(a["pilot_correct"])
    for kind in ("rps", "rign", "correct"):
        assert reasoning.leave_one_out(reasoning.rewards(options, 0, kind)) == pytest.approx(a[f"screen_{kind}"])


@needs_tiny
def test_prompts_token_spans_and_option_order():
    _, tok, _, _ = fresh()
    assert [examples.token_ids(tok, readout.prompt_text(tok, p)) for p in PAIRS] == GOLDEN["heads"]
    for p in PAIRS:
        assert [list(map(list, h)) for h in option_readout.option_heads(tok, p)] == \
            [list(map(list, h)) for h in GOLDEN["option_heads"][p["id"]]]
    assert option_readout.code_ids(tok).tolist() == GOLDEN["code_ids"]
    assert readout.level_ids(tok).tolist() == GOLDEN["level_ids"]
    rng = random.Random(0)
    for p, want in zip(PAIRS, GOLDEN["option_examples"]):
        ex = examples.option_example(tok, p, examples.one_hot(TARGETS[p["id"]]), RIGN, rng)
        assert {k: ex[k] for k in want} == want
    # The recorded draws are what draw() makes of the same replies.
    for p, group in zip(PAIRS, groups()):
        for text, (answer, sampled, forced) in zip(GOLDEN["replies"][p["id"]], group):
            assert readout.answer_after(tok, text) == (answer, forced)
            assert examples.token_ids(tok, text) == sampled


@needs_tiny
@pytest.mark.parametrize("arm, rationale, share", [("immediate", None, 0.), ("sampled", None, 0.),
                                                   ("rps50", "rps", .5), ("correct30", "correct", .3),
                                                   ("terra70", "teacher", .7)])
def test_the_pilots_updates(arm, rationale, share):
    model, tok, params, opt = fresh()
    levels = readout.level_ids(tok)
    g = ([[(examples.token_ids(tok, readout.MARKER), [], False)] for _ in PAIRS] if arm == "immediate"
         else groups())
    # The pilot's joint arms always mixed; its answer-only arms never did.
    record = reasoning.update(model, params, opt, PAIRS, GOLDEN["heads"], g, levels,
                              {k: str(v) for k, v in TARGETS.items()}, answer_rule="rps",
                              rationale=rationale, share=share, traces=traces(tok))
    same(f"pilot/{arm}", record, params, {"rps": "loss"})


@needs_tiny
@pytest.mark.parametrize("case, rationale, share", [
    ("sampled0", None, 0.), ("rps50", "rps", .5), ("rign50", "rign", .5), ("correct50", "correct", .5),
    ("correct100", "correct", 1.), ("rps100", "rps", 1.), ("terrapost50", "teacher", .5)])
def test_the_screens_updates(case, rationale, share):
    model, tok, params, opt = fresh()
    record = reasoning.update(model, params, opt, PAIRS, GOLDEN["heads"], groups(), readout.level_ids(tok),
                              TARGETS, answer_rule=RIGN, rationale=rationale, share=share, traces=traces(tok))
    same(f"screen/{case}", record, params)


@needs_tiny
@pytest.mark.parametrize("share", [.5, 1.])
def test_zero_signal_skips_at_100_and_falls_back_to_the_answer_below(share):
    """Every draw alike: no rationale is reinforced. At 100% nothing moves; at 50% the step
    is the answer's alone, exactly PRDO's."""
    model, tok, params, opt = fresh()
    alike = [[g[0]] * 4 for g in groups()]
    before = fingerprint(params)
    record = reasoning.update(model, params, opt, PAIRS, GOLDEN["heads"], alike, readout.level_ids(tok),
                              TARGETS, answer_rule=RIGN, rationale="correct", share=share)
    same(f"screen/correct{int(share * 100)}_no_signal", record, params)
    if share == 1:
        assert record["combined_norm"] == 0 and fingerprint(params) == before
    else:
        prdo, tok2, prdo_params, prdo_opt = fresh()
        reasoning.update(prdo, prdo_params, prdo_opt, PAIRS, GOLDEN["heads"], alike, readout.level_ids(tok2),
                         TARGETS, answer_rule=RIGN)
        assert sum(fingerprint(params), []) == pytest.approx(sum(fingerprint(prdo_params), []), rel=1e-6)


@needs_tiny
def test_option_sft_and_teacher_updates():
    model, tok, params, opt = fresh()
    record = reasoning.direct_update(model, tok, params, opt, PAIRS, TARGETS, random.Random(0), answer_rule=RIGN)
    same("screen/sft", record, params)
    heads = {p["id"]: h for p, h in zip(PAIRS, GOLDEN["heads"])}
    for share in (.5, 1.):
        model, tok, params, opt = fresh()
        record = reasoning.direct_update(model, tok, params, opt, PAIRS, TARGETS, random.Random(0),
                                         answer_rule=RIGN, heads=heads, traces=traces(tok), share=share)
        same(f"screen/terra{int(share * 100)}", record, params)


@needs_tiny
def test_reading_helpers():
    model, tok, _, _ = fresh()
    heads, g = GOLDEN["heads"], groups()
    nll = reasoning.token_losses(model, heads[0], [item[1] for item in g[0] if item[1]])
    assert nll.tolist() == pytest.approx(GOLDEN["token_losses"], rel=1e-5)
    read = readout.read_after(model, [heads[0] + g[0][0][0], heads[1] + g[1][1][0]], readout.level_ids(tok))
    assert sum(read, []) == pytest.approx(sum(GOLDEN["read_after"], []), rel=1e-5)
    found = option_readout.option_probabilities(model, tok, PAIRS)
    assert found.keys() == GOLDEN["option_probabilities"].keys()
    for k, v in GOLDEN["option_probabilities"].items():
        assert found[k] == pytest.approx(v, rel=1e-5)


@needs_tiny
def test_a_supplied_marker_never_earns_policy_credit(monkeypatch):
    """A reply that never closed its reasoning is read after the forced marker, but the
    tokens reinforced are exactly those sampled: no marker token is among them."""
    model, tok, params, opt = fresh()
    marker = examples.token_ids(tok, readout.MARKER)
    replayed = []
    real = reasoning.token_losses

    def spy(model_, head, replies):
        replayed.extend(replies)
        return real(model_, head, replies)

    monkeypatch.setattr(reasoning, "token_losses", spy)
    g = groups()
    reasoning.update(model, params, opt, PAIRS, GOLDEN["heads"], g, readout.level_ids(tok), TARGETS,
                     answer_rule=RIGN, rationale="rps", share=.5)
    sampled = [item[1] for group in g for item in group]
    assert replayed and all(list(r) in sampled for r in replayed)
    forced = [item for group in g for item in group if item[2]]
    assert forced and all(item[0][-len(marker):] == marker for item in forced)
    assert all(list(r)[-len(marker):] != marker for r in replayed)


def test_rule_names():
    assert reasoning.RULES["rign"] == RIGN and RIGN in losses.READOUT_RULES
