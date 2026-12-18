"""Small CPU checks of the SFT objective. No tokenizer or model download needed."""

from pathlib import Path

import pytest
import torch

from labels import sources
from scoring import losses
from sft import builders, train


@pytest.mark.parametrize("rule", losses.READOUT_RULES)
def test_sft_and_ordered_digits_have_the_same_loss_and_gradients(rule):
    # A, B, C, D mean 2, 0, 3, 1. Token 0 is very likely but isn't an option.
    levels, codes = [2, 0, 3, 1], [4, 6, 1, 2]
    logits = torch.tensor([[99., 0.1, -0.5, 0., 0.2, 0., 0.3]], requires_grad=True)
    example = {"kind": "codes", "code_ids": codes, "levels": levels,
               "target": [1., 0., 0., 0.], "loss": rule}
    loss, probs = train.target_loss(logits, example, None)
    assert probs.sum().item() == pytest.approx(1)
    loss.backward()
    assert logits.grad.nonzero()[:, 1].tolist() == sorted(codes)

    digits = logits.detach()[0, [6, 2, 4, 1]].requires_grad_()
    ordered_loss = losses.option_loss(digits, 2, rule)
    ordered_loss.backward()
    assert loss.item() == pytest.approx(ordered_loss.item())
    torch.testing.assert_close(logits.grad[0, codes], digits.grad[levels])


def test_rps_counts_crossed_thresholds():
    assert builders.B2_LOSSES["option_b2rps"] == "rps"
    sure = torch.eye(4)
    assert [losses.rps(row, sure[0]).item() for row in sure] == [0, 1, 2, 3]
    p = torch.tensor([.1, .2, .3, .4])
    assert losses.rps(p, sure[2]).item() == pytest.approx(.1**2 + .3**2 + (.6 - 1)**2)


def test_thermometer_log_scores_both_sides_of_each_threshold():
    assert builders.B2_LOSSES["option_b2tlog"] == "thermometer_log"
    p = torch.tensor([.1, .2, .3, .4])
    # With y=2, the observed events are Y>0, Y>1 and Y<=2.
    loss = losses.option_loss(p.log(), 2, "thermometer_log")
    torch.testing.assert_close(loss, -torch.tensor([.9, .7, .6]).log().sum())


@pytest.mark.parametrize("y", range(4))
def test_thermometer_log_matches_explicit_logsumexp_and_gradient(y):
    logits = torch.tensor([5., 0., -2., -80.], dtype=torch.float64, requires_grad=True)
    expected = sum(logits.logsumexp(0) - (logits[:k+1] if y <= k else logits[k+1:]).logsumexp(0)
                   for k in range(3))
    actual = losses.option_loss(logits, y, "thermometer_log")
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, logits), torch.autograd.grad(expected, logits))


@pytest.mark.parametrize("y", [0, 3])
def test_thermometer_log_preserves_extreme_tail_gradients(y):
    logits = torch.zeros(4)
    logits[3 - y] = 150.
    loss = losses.option_loss(logits.requires_grad_(), y, "thermometer_log")
    loss.backward()
    assert 445 < loss.item() < 450
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[y] < -1 and logits.grad[3 - y].item() == pytest.approx(3., rel=1e-5)


def test_extreme_log_loss_still_corrects_the_wrong_prediction():
    logits = torch.tensor([-120., 0., 0., 0.], requires_grad=True)
    loss = losses.option_loss(logits, 0, "log")
    loss.backward()
    assert loss.item() > 120
    torch.testing.assert_close(logits.grad, logits.detach().softmax(-1) - torch.eye(4)[0])


def test_smoothing_changes_training_only_and_validation_tracks_both_ordinal_scores():
    assert builders.B2_LOSSES["option_b2ls"] == "smooth"
    example = {"kind": "codes", "input_ids": [0], "code_ids": [0, 1, 2, 3],
               "levels": [2, 0, 3, 1], "target": [1., 0., 0., 0.], "loss": "smooth"}
    logits = torch.tensor([[.3, .1, .4, .2]]).log().requires_grad_()
    loss, _ = train.target_loss(logits, example, None)
    loss.backward()
    torch.testing.assert_close(logits.grad, logits.detach().exp() - torch.tensor([[.925, .025, .025, .025]]))

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = torch.nn.Parameter(logits.detach())

        def forward(self, input_ids):
            return type("Output", (), {"logits": self.logits[None]})()

    scores = train.validate(Model(), [example], torch.tensor([]))
    assert scores["validation_loss"] == pytest.approx(-logits[0, 0].item())
    assert scores["option_rps"] == pytest.approx(.1**2 + .3**2 + .4**2)
    assert scores["option_thermometer_log"] == pytest.approx(-torch.tensor([.9, .7, .6]).log().sum())
    assert example["loss"] == "smooth"


def test_last_partial_batch_is_averaged_over_its_actual_size(monkeypatch):
    model = torch.nn.Linear(1, 1, bias=False)
    model.weight.data.zero_()
    monkeypatch.setattr(train, "loss_of", lambda *args: model.weight.sum())
    optimizer = torch.optim.SGD(model.parameters(), lr=1.)
    run = train.Run(train.tuning_.Tuning(), [], None, None, False)
    run.scheduler = train.tuning_.scheduler(optimizer, run.tuning, 2)
    train.train_epoch(model, [{}, {}, {}], None, None, optimizer, 2, {}, run)
    assert model.weight.item() == -2


def test_answer_only_labels_reject_distributions(tmp_path):
    (tmp_path / "levels.json").write_text('{"p1": [0.1, 0.2, 0.3, 0.4]}')
    with pytest.raises(ValueError, match="single level"):
        sources.training_levels(tmp_path)


def test_legacy_logs_accept_answer_only_and_preserve_rounded_scores(monkeypatch):
    def stored(**answer):
        return {"answers": {sources.NAME: answer}}
    monkeypatch.setattr(sources, "answers_by_pair",
                        lambda _: {"a": stored(level=0), "b": stored(level=3, score=1.5)})
    assert sources.outcomes(Path("jev")) == {"a": "0", "b": "2"}
