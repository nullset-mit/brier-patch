"""Tests for the matched RPS continuations (rl/pilot.py) and the shared pieces they use."""
import json
import os
import sys

import pytest
import torch

from elicitation import examples, readout
from model import vllm_rollouts
from model.lora import load
from rl import curriculum, pilot, prdo, reasoning
from scoring import losses


def test_unused_batches():
    data = list(range(2507))
    first = curriculum.unused_batches(data, 100, 0, 0)
    second = curriculum.unused_batches(data, 100, 100, 0)
    assert first + second == curriculum.unused_batches(data, 200, 0, 0)
    assert len(set(sum(first + second, []))) == 1600
    with pytest.raises(ValueError):
        curriculum.unused_batches(data, 100, 300, 0)


@pytest.mark.parametrize("share", [.3, .5, .7])
def test_relative_gradient_norms_and_zero_signal(share):
    p = torch.nn.Parameter(torch.zeros(2))
    q = torch.nn.Parameter(torch.zeros(1))
    p.grad = torch.tensor([0., 12.])
    info = reasoning.mix_gradients([p, q], [torch.tensor([3., 0.]), torch.tensor([4.])], share)
    assert info["cosine"] == 0
    assert p.grad.tolist() == pytest.approx([3*(1-share), 5*share])
    assert q.grad.item() == pytest.approx(4*(1-share))
    p.grad = None
    assert reasoning.mix_gradients([p], [torch.tensor([2., 1.])], share)["reasoning_share"] == 0.
    assert p.grad.tolist() == [2., 1.]


def test_correctness_and_rps_are_different():
    options = torch.tensor([[4., 1., 2., 1.], [5., 0., 0., 2.], [1., 2., 0., 3.]])
    scores = torch.stack([losses.option_loss(row, 0, "rps") for row in options])
    assert reasoning.leave_one_out(reasoning.rewards(options, 0, "correct")) == [.5, .5, -1.]
    a = reasoning.leave_one_out([-s.item() for s in scores])
    assert a == pytest.approx(reasoning.leave_one_out(reasoning.rewards(options, 0, "rps")))
    assert sum(a) == pytest.approx(0.) and a[1] > a[0] > a[2]


@pytest.mark.skipif(not os.environ.get("JUDGE_TINY_MODEL"), reason="needs tiny Qwen")
def test_pilot_continues_adapter_on_same_pairs(tmp_path, monkeypatch):
    base = os.environ["JUDGE_TINY_MODEL"]
    model, tok = load(base, "cpu")
    model.eval()
    levels = readout.level_ids(tok)
    prompts = [[55, 56, 57], [55, 56, 57, 58]]
    preds = readout.batch_logits(model, prompts, levels)
    for p, scores in zip(prompts, preds):
        single, _ = readout.logits(model, p, levels)
        torch.testing.assert_close(scores, single, atol=1e-5, rtol=1e-4)
    nll = reasoning.token_losses(model, prompts[0], prompts)
    for p, value in zip(prompts, nll):
        ids = prompts[0] + p
        logits = model(input_ids=torch.tensor([ids])).logits[0]
        torch.testing.assert_close(value, -prdo.rationale_logp(logits, ids, 3, len(ids)))
    model.save_pretrained(tmp_path / "start")
    def fake_post(url, req):
        if not url.endswith("completions"):
            return {}
        replies = [f"Test {i}.</reasoning>" for i in range(req["n"])]
        return {"choices": [{"text": s, "token_ids": examples.token_ids(tok, s)} for s in replies]}
    monkeypatch.setattr(vllm_rollouts, "post", fake_post)
    data = [{"id": s, "article": "Prices rose.", "headline": "Prices up.", "split": s}
            for s in ["train", "validation"]]
    (tmp_path / "pairs.json").write_text(json.dumps({"articles": data}))
    (tmp_path / "levels.json").write_text(json.dumps({"train": 1, "validation": 3}))
    (tmp_path / "terra.json").write_text(json.dumps({"train": {"level": "1", "reasoning": "Test."}}))
    arms = ["immediate", "sampled", "rps30", "correct50", "terra70"]
    monkeypatch.setattr(sys, "argv", ["pilot.py", *arms, "--pairs", str(tmp_path/"pairs.json"),
                        "--logs", str(tmp_path), "--start", str(tmp_path/"start"), "--base", base,
                        "--device", "cpu", "--offset", "0", "--steps", "1", "--out", str(tmp_path),
                        "--terra", str(tmp_path/"terra.json")])
    pilot.main()
    for arm in arms:
        d = tmp_path / arm
        records = [json.loads(r) for r in (d/"validation.jsonl").read_text().splitlines()]
        assert [r["step"] for r in records] == [0, 1]
        assert all(p["id"] == "validation" for r in records for p in r["readouts"])
        step = json.loads((d/"train_log.jsonl").read_text())
        assert step["ids"] == ["train"]
        assert (d/"adapter"/"adapter_model.safetensors").exists()
        if arm == "terra70":
            assert step["reasoning_share"] == .7
