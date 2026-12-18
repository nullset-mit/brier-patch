"""PRDO's pieces, and two short runs (training, then reading the gold pairs) on the
tiny Qwen3.5 (JUDGE_TINY_MODEL; tests/make_tiny_model.py)."""

import json
import os
import sys

import pytest
import torch

from elicitation import examples, readout
from labels import sources
from rl import prdo
from scoring import losses

TINY = os.environ.get("JUDGE_TINY_MODEL")


def test_the_rationale_ends_at_its_closing_tag_or_the_marker_is_forced():
    assert readout.rationale_of("It fits.</reasoning>\n<answer>3</answer>") == ("It fits.", False)
    assert readout.rationale_of("It fits and then it rambles") == ("It fits and then it rambles", True)


def test_readout_rules_are_best_at_the_outcome_and_proper():
    sure, spread = torch.tensor([0.0, 0.0, 0.0, 1.0]), torch.full((4,), 0.25)
    for rule in losses.READOUT_RULES:
        assert losses.option_loss(sure.clamp_min(1e-6).log(), 3, rule) < losses.option_loss(spread.log(), 3, rule)
        truth = torch.tensor([0.1, 0.2, 0.3, 0.4])
        risk = lambda u: sum(truth[y] * losses.option_loss(u.log(), y, rule) for y in range(4))
        assert risk(truth) < risk(torch.tensor([0.05, 0.15, 0.3, 0.5]))


def openjev_single_surrogate(u, logp_r, y):
    """openjev-rlcd's estimators.single_surrogate (MIT), without the shaping terms."""
    m = u.shape[0]
    r = 2 * u[:, y] - (u * u).sum(1)
    local = r.detach() / m
    adv = local - (local.sum() - local) / (m - 1)
    return -(r.mean() + (adv * logp_r).sum())


def test_the_rlcd_term_has_openjev_rlcds_gradient():
    """Per rationale, as the training loop does it: the Brier loss of its readout minus
    c * advantage * log pi(rationale), summed and divided by M."""
    torch.manual_seed(0)
    m, y, c = 4, 2, 0.3
    logits, logp = torch.randn(m, 4, requires_grad=True), torch.randn(m, requires_grad=True)
    scores = [losses.option_loss(row, y, "brier") for row in logits]
    advantages = prdo.leave_one_out([-score.item() for score in scores])
    ours = sum(scores[i] - c * advantages[i] * logp[i] for i in range(m)) / m
    ours_grads = torch.autograd.grad(ours, [logits, logp])
    u = torch.softmax(logits, -1)
    theirs_grads = torch.autograd.grad(openjev_single_surrogate(u, c * logp, y), [logits, logp])
    for a, b in zip(ours_grads, theirs_grads):
        assert a == pytest.approx(b, abs=1e-6)


@pytest.fixture
def tiny():
    if not TINY:
        pytest.skip("JUDGE_TINY_MODEL not set")
    return TINY


def test_the_readout_follows_the_marker(tiny):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tiny)
    text = readout.prompt_text(tokenizer, {"article": "Prices rose 4%.", "headline": "Prices rise"})
    assert text.endswith("<reasoning>\n")
    ids, start = readout.inputs(tokenizer, text, "It says so.")
    assert tokenizer.decode(ids[start:]) == "It says so.</reasoning>\n<answer>"


def test_the_rationale_log_probability_covers_the_rationale_tokens_only(tiny):
    from transformers import AutoTokenizer

    from model.lora import load
    tokenizer = AutoTokenizer.from_pretrained(tiny)
    model, _ = load(tiny, "cpu")
    text = readout.prompt_text(tokenizer, {"article": "Prices rose 4%.", "headline": "Prices rise"})
    for rationale, kept in [("It says so", "It says so"), ("It says so.", "It says so")]:   # "." joins "</"
        ids, start = readout.inputs(tokenizer, text, rationale)
        end = readout.rationale_end(tokenizer, text, rationale, ids)
        assert tokenizer.decode(ids[start:end]) == kept
        assert tokenizer.decode(ids[end:]).endswith("</reasoning>\n<answer>")
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([ids])).logits[0]
        expected = sum(torch.log_softmax(logits[i - 1].float(), -1)[ids[i]] for i in range(start, end))
        assert prdo.rationale_logp(logits, ids, start, end).item() == pytest.approx(expected.item(), abs=1e-4)


def test_rlcd_stage_two_trains(tiny, tmp_path, monkeypatch):
    pairs = [{"id": f"p{i}", "split": "validation" if i < 1 else "train",
              "article": f"Article {i}: prices rose {i}%.", "headline": f"Prices rise {i}%"} for i in range(4)]
    path = tmp_path / "pairs.json"
    path.write_text(json.dumps({"articles": pairs}))
    monkeypatch.setattr(sources, "outcomes", lambda log: {p["id"]: str(i % 4) for i, p in enumerate(pairs)})
    out = tmp_path / "rlcd"
    monkeypatch.setattr(sys, "argv", ["prdo.py", "--pairs", str(path), "--logs", str(tmp_path), "--base", tiny,
                                      "--out", str(out), "--steps", "1", "--pairs-per-step", "2",
                                      "--rationales", "3", "--max-new", "8", "--checkpoints", "",
                                      "--rule", "brier", "--score-function", "0.3", "--kl-beta", "0.04",
                                      "--device", "cpu"])
    prdo.main()
    log = [json.loads(line) for line in (out / "train_log.jsonl").read_text().splitlines()]
    assert len(log) == 1 and log[0]["rationale_log_ratio"] is not None and (out / "adapter").exists()
    assert log[0]["anchor_kl"] is None


def test_training_then_reading_the_gold_pairs(tiny, tmp_path, monkeypatch):
    pairs = [{"id": f"p{i}", "split": "validation" if i < 2 else "train",
              "article": f"Article {i}: prices rose {i}%.", "headline": f"Prices rise {i}%"} for i in range(6)]
    path = tmp_path / "pairs.json"
    path.write_text(json.dumps({"articles": pairs}))
    monkeypatch.setattr(sources, "outcomes", lambda log: {p["id"]: str(i % 4) for i, p in enumerate(pairs)})
    out = tmp_path / "prdo"
    monkeypatch.setattr(sys, "argv", ["prdo.py", "--pairs", str(path), "--logs", str(tmp_path), "--base", tiny,
                                      "--out", str(out), "--steps", "2", "--pairs-per-step", "2",
                                      "--rationales", "2", "--max-new", "8", "--checkpoints", "0",
                                      "--anchor", "0.01", "--device", "cpu"])
    prdo.main()
    log = [json.loads(line) for line in (out / "train_log.jsonl").read_text().splitlines()]
    assert [r["step"] for r in log] == [1, 2] and log[0]["anchor_kl"] is not None
    assert (out / "adapter").exists() and (out / "validation.jsonl").exists()
    monkeypatch.setattr(prdo, "gold_pairs", lambda limit: (pairs[:3], {p["id"]: "3" for p in pairs[:3]}))
    monkeypatch.setattr(sys, "argv", ["prdo.py", "--evaluate", "tiny", "--base", tiny, "--adapter",
                                      str(out / "adapter"), "--out", str(tmp_path / "eval"),
                                      "--eval-rationales", "2", "--max-new", "8", "--device", "cpu"])
    prdo.main()
    rows = json.loads((tmp_path / "eval" / "tiny" / "post_rationale.json").read_text())
    assert len(rows) == 3 and all(len(r["readouts"]) == 2 and abs(sum(r["readouts"][0]) - 1) < 1e-4
                                  for r in rows)


def test_empty_rationale_and_singleton_baseline():
    assert prdo.rationale_logp(torch.zeros(3, 5), [1, 2, 3], 1, 1).item() == 0
    with pytest.raises(ValueError, match="at least two"):
        prdo.leave_one_out([0.5])


def test_validation_uses_full_precision():
    rows = [{"id": "x", "readouts": [[1e-7, 0., 0., 1 - 1e-7]], "forced": [False]}]
    scores = prdo.scores(rows, {"x": "0"})
    assert scores["log_loss"] == pytest.approx(16.118096)
    assert scores["rps"] == pytest.approx(3.)
    assert scores["thermometer_log"] == pytest.approx(3 * 16.118096)


@pytest.mark.parametrize("method", ["rps", "thermometer_log", "rlvr"])
def test_validation_samples_the_updated_adapter(method, tiny, tmp_path, monkeypatch):
    """Exercise a real optimizer step against a fake vLLM endpoint."""
    from transformers import AutoTokenizer

    from model import vllm_rollouts
    from rl import grpo

    tokenizer = AutoTokenizer.from_pretrained(tiny)
    seen = []

    def post(url, body):
        if not url.endswith("/completions"):
            return {}
        seen.append(body["model"])
        assert isinstance(body["prompt"][0], int)
        if method != "rlvr":
            return {"choices": [{"text": "Matches.</reasoning>"}] * body["n"]}
        replies = [f"Matches.</reasoning>\n<answer>{i}</answer>" for i in range(body["n"])]
        return {"choices": [{"token_ids": examples.token_ids(tokenizer, text),
                             "finish_reason": "stop"} for text in replies]}

    monkeypatch.setattr(vllm_rollouts, "post", post)
    monkeypatch.setattr(prdo, "post", post)
    pairs = [{"id": split, "split": split, "article": "Prices rose.", "headline": "Prices rise"}
             for split in ("train", "validation")]
    path = tmp_path / "pairs.json"
    path.write_text(json.dumps({"articles": pairs}))
    (tmp_path / "levels.json").write_text(json.dumps({p["id"]: 1 for p in pairs}))
    args = ["prdo.py", "--rule", method] if method != "rlvr" else ["grpo.py", "rlvr", "--group", "2"]
    monkeypatch.setattr(sys, "argv", args + ["--rollouts", "vllm", "--base", tiny, "--device", "cpu",
                                            "--pairs", str(path), "--logs", str(tmp_path),
                                            "--out", str(tmp_path), "--steps", "1", "--checkpoints", "0"])
    assert (prdo if method != "rlvr" else grpo).main() == 0
    assert seen == ["step0", "step0", "step1"]  # initial validation, training, final validation


def test_brier_reaches_rationale_activations_with_fixed_token_ids(tiny):
    """Holding the generated tokens fixed still allows gradients through attention."""
    from model.lora import load
    model, tokenizer = load(tiny, "cpu")
    model.eval()
    text = readout.prompt_text(tokenizer, {"article": "Prices rose.", "headline": "Prices rise"})
    ids, start = readout.inputs(tokenizer, text, "Prices rose")
    embeddings = []
    hook = model.get_input_embeddings().register_forward_hook(
        lambda module, inputs, output: embeddings.append(output.requires_grad_()))
    try:
        options, logits = readout.logits(model, ids, readout.level_ids(tokenizer))
        loss = losses.option_loss(options, 2, "brier")
        inputs_grad, logits_grad = torch.autograd.grad(loss, (embeddings[0], logits))
    finally:
        hook.remove()
    assert inputs_grad[0, start].abs().sum() > 0
    assert logits_grad[:-1].count_nonzero() == 0
    assert logits_grad[-1].count_nonzero() == 4
