"""Every variant's examples build and train on a tiny random Qwen3.5 (CPU).

Needs JUDGE_TINY_MODEL: a directory with a tiny Qwen3.5 checkpoint and the
real Qwen3.5-2B tokenizer (the tests skip without it). Build it with make_tiny_model.py.
"""

import json
import math
import os
import random
import sys
from pathlib import Path

import pytest
import torch

from elicitation import examples, prompts
from labels import sources
from model.lora import load
from scoring import losses
from sft import anchor as anchoring
from sft import builders, train

TINY = os.environ.get("JUDGE_TINY_MODEL")
# Every example's logits span the whole vocabulary, so this is real CPU work. A thread
# per core is no faster than four, and much slower when anything else is running.
torch.set_num_threads(4)
pytestmark = pytest.mark.skipif(not TINY, reason="JUDGE_TINY_MODEL not set")

PAIRS = [{"id": f"p{i}", "split": "train", "article": f"Article {i}. Prices rose 4%.",
          "headline": f"Prices rise {i}%"} for i in range(3)]
SHARES = {"0": 0.05, "1": 0.15, "2": 0.3, "3": 0.5}


@pytest.fixture(scope="module")
def model_and_tokenizer():
    return load(TINY, "cpu")


@pytest.fixture
def fake_logs(monkeypatch):
    """sources.py's readers, answering from fixed values instead of logs."""
    reasoning = json.dumps("The headline matches the article.")
    verbalized = f'{{"reasoning": {reasoning}, "headline_accuracy": {{"0": 0.1, "1": 0.1, "2": 0.3, "3": 0.5}}}}'
    answer = f'{{"reasoning": {reasoning}, "headline_accuracy": "3"}}'
    confidence = f'{{"reasoning": {reasoning}, "headline_accuracy": 0.8}}'
    ids = [p["id"] for p in PAIRS]
    monkeypatch.setattr(builders, "log_in", lambda logs, kind, prefix="": prefix + kind)
    monkeypatch.setattr(sources, "outcomes", lambda log: dict.fromkeys(ids, "2"))
    monkeypatch.setattr(sources, "distributions", lambda log: dict.fromkeys(ids, SHARES))
    monkeypatch.setattr(sources, "answered_levels", lambda log: dict.fromkeys(ids, "3"))
    monkeypatch.setattr(sources, "replies", lambda log, *keys, answered_only=True: {
        i: [verbalized] if keys == ("reply",) else [answer, confidence] for i in ids})
    monkeypatch.setattr(sources, "answers_by_pair", lambda log: {
        i: {"answers": {"headline_accuracy": {"level": 3, "confidence": 0.8}}} for i in ids})
    monkeypatch.setattr(builders, "terra_replies", lambda logs: {
        i: {"reasoning": "It says so.", "level": "2"} for i in ids})


IDS = {p["id"] for p in PAIRS}
CASES = [(v, "") for v in builders.VARIANTS if v != "conftuner_k"] + [
    ("conftuner_k", "warm"), ("conftuner_k", "tune")]


def build_and_train(name: str, phase: str, model, tokenizer) -> list[dict]:
    """The variant's examples, each taken through a training step."""
    variant = builders.plain(name)
    built = builders.build(name, PAIRS, Path("logs"), tokenizer, 0, IDS, phase)
    assert built, "no examples"
    digits = torch.tensor([examples.single_token(tokenizer, str(d)) for d in range(10)])
    anchor = None
    if variant in builders.ANCHORED:
        anchor = (anchoring.fit(model, built) if variant.startswith(("option", "p_true"))
                  else anchoring.Anchor(weight=0.0))
        anchor.weight = 0.5
    for example in built:
        loss = train.loss_of(model, example, digits, anchor)
        assert torch.isfinite(loss)
        loss.backward()
    return built


@pytest.mark.parametrize(("variant", "phase"), CASES)
def test_variant_builds_and_trains(variant, phase, model_and_tokenizer, fake_logs):
    build_and_train(variant, phase, *model_and_tokenizer)


def test_answer_sft_scores_only_the_level_and_wants_jevs(model_and_tokenizer, fake_logs):
    _, tokenizer = model_and_tokenizer
    for example in builders.build("answer_sft", PAIRS, Path("logs"), tokenizer, 0, IDS):
        scored = [i for i, label in enumerate(example["labels"]) if label != examples.IGNORED]
        assert len(scored) == 1 and scored[0] >= example["reply_start"]
        # Jev's level (2), not the level the untrained model answered (3), after its reasoning.
        assert tokenizer.decode([example["input_ids"][scored[0]]]).strip('"') == "2"
        reply = tokenizer.decode(example["input_ids"][example["reply_start"]:])
        assert reply.startswith('{"reasoning":"The headline matches the article.","headline_accuracy":"2"}')


def test_a_round_3_name_is_the_same_variant(model_and_tokenizer, fake_logs):
    _, tokenizer = model_and_tokenizer
    assert builders.plain("m_p_true_b2k") in builders.ANCHORED
    assert builders.plain("s_option_b2l") == "option_b2l" and builders.plain("text_b2") == "text_b2"
    for variant in ("option_b2", "answer_sft"):
        assert (builders.build("m_" + variant, PAIRS, Path("logs"), tokenizer, 0, IDS)
                == builders.build(variant, PAIRS, Path("logs"), tokenizer, 0, IDS))


def test_option_targets_follow_the_shuffled_codes(model_and_tokenizer):
    _, tokenizer = model_and_tokenizer
    example = examples.option_example(tokenizer, PAIRS[0], SHARES, "log", random.Random(3))
    prompt = tokenizer.decode(example["input_ids"])
    for code, share in zip("ABCD", example["target"], strict=True):
        level = next(lv for lv, s in SHARES.items() if s == share)
        assert f"{code}: level {level}:" in prompt


def test_prompt_ends_with_thinking_off(model_and_tokenizer):
    _, tokenizer = model_and_tokenizer
    text = examples.chat_text(tokenizer, [prompts.answer_prompt(PAIRS[0])])
    assert text.rstrip().endswith("</think>")


def test_conftuner_slots_point_at_the_digits(model_and_tokenizer, fake_logs):
    _, tokenizer = model_and_tokenizer
    for example in builders.build("conftuner", PAIRS[:1], Path("logs"), tokenizer, 0, IDS):
        for first, tenths, _ in example["slots"]:
            assert tokenizer.decode([example["input_ids"][first]]) in {"0", "1"}
            assert tokenizer.decode(example["input_ids"][first + 1: tenths]) == "."


def test_a_trained_models_answers_are_read_under_its_full_name():
    assert builders.log_in(Path("logs"), "option_b2", "m_") == Path("logs/m_option_b2_on_pairs")
    assert builders.log_in(Path("logs"), "option", "m_") == Path("logs/base_option")
    assert builders.prefix_of("m_text_b2w") == "m_" and builders.prefix_of("text_b2") == ""


def test_warm_start_continues_the_named_adapter(model_and_tokenizer, tmp_path):
    model, _ = model_and_tokenizer
    model.save_pretrained(tmp_path / "m_option_b2")
    started, _ = load(TINY, "cpu", tmp_path / "m_option_b2")
    trainable = [n for n, p in started.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in n for n in trainable)
    saved = dict(model.named_parameters())
    for name, value in started.named_parameters():
        if "lora_" in name:
            assert torch.equal(value, saved[name])


def test_train_builds_under_the_full_name(monkeypatch, tmp_path):
    """train.py hands builders the prefixed name: m_text_b2w reads m_option_b2_on_pairs."""
    pairs = tmp_path / "pairs.json"
    pairs.write_text(json.dumps({"articles": PAIRS}))

    class Built(Exception):
        pass

    def build(name, *args, **kwargs):
        raise Built(name)

    class Stand:  # in for the model: no parameters to train
        def parameters(self):
            return [torch.nn.Parameter(torch.zeros(1))]

    monkeypatch.setattr(builders, "build", build)
    monkeypatch.setattr(train, "load", lambda *a, **k: (Stand(), None))
    monkeypatch.setattr(examples, "single_token", lambda tokenizer, text: 0)
    (tmp_path / "m_option_b2").mkdir()
    (tmp_path / "m_option_b2" / "adapter_config.json").write_text("{}")
    monkeypatch.setattr(sys, "argv", ["train.py", "m_text_b2w", "--pairs", str(pairs), "--logs",
                                      "logs", "--out", str(tmp_path / "m_text_b2w"), "--device", "cpu"])
    with pytest.raises(Built, match="^m_text_b2w$"):
        train.main()


def test_a_probability_is_shown_as_its_bins_midpoint():
    assert [examples.bin_text(p) for p in (0.0, 0.04, 0.1, 0.349, 0.96, 1.0)] == [
        "0.05", "0.05", "0.15", "0.35", "0.95", "0.95"]


def test_binned_slot_points_at_the_bin_digit(model_and_tokenizer, fake_logs):
    """The scored position holds the digit of "0.d5", and the prompt asks for bins."""
    _, tokenizer = model_and_tokenizer
    for example in builders.build("m_conftuner_b", PAIRS, Path("logs"), tokenizer, 0, IDS):
        position, outcome = example["slot"]
        # SHARES gives level 3 (the answer) 0.5: bin 0.55; Jev's level is 2, so wrong.
        assert tokenizer.decode(example["input_ids"][position]) == "5"
        assert tokenizer.decode(example["input_ids"][position - 2: position + 2]) == "0.55"
        assert outcome == 0.0
        assert "Each value is one of 0.05, 0.15" in tokenizer.decode(example["input_ids"])


def test_binned_brier_prefers_the_bin_nearest_the_outcome():
    digits = torch.arange(10)
    sure_low, sure_high = torch.full((10,), -9.0), torch.full((10,), -9.0)
    sure_low[0], sure_high[9] = 9.0, 9.0
    wrong = losses.binned_brier(losses.binned_distribution(sure_high, digits), 0.0)
    right = losses.binned_brier(losses.binned_distribution(sure_low, digits), 0.0)
    assert right == pytest.approx(0.05 ** 2, abs=1e-4) and wrong == pytest.approx(0.95 ** 2, abs=1e-4)


def test_a_stated_zero_stays_zero(fake_logs, monkeypatch):
    monkeypatch.setattr(sources, "answers_by_pair", lambda log: {
        "p0": {"answers": {"headline_accuracy": {"level": 3, "confidence": 0.0}}}})
    assert builders.stated_distributions(Path("logs"))["p0"]["3"] == 0.0


def test_training_that_only_makes_things_worse_keeps_the_start(model_and_tokenizer, monkeypatch,
                                                              tmp_path):
    """Epoch 0 is saved first; a worse epoch does not replace it, and a stale file goes."""
    pairs = tmp_path / "pairs.json"
    pairs.write_text(json.dumps({"articles": PAIRS + [dict(PAIRS[0], id="v0", split="validation")]}))
    out = tmp_path / "m_option_b2"
    out.mkdir()
    (out / "stale.txt").write_text("old")
    losses_seen = iter([1.0, 2.0])
    model, tokenizer = model_and_tokenizer
    saved = []
    monkeypatch.setattr(train, "load", lambda *a, **k: (model, tokenizer))
    monkeypatch.setattr(train, "validate", lambda *a: {"validation_loss": next(losses_seen)})
    monkeypatch.setattr(train, "train_epoch", lambda *a: None)
    monkeypatch.setattr(builders, "build", lambda *a, **k: [{"kind": "text"}])
    monkeypatch.setattr(model, "save_pretrained", lambda path: (saved.append(path),
                                                                path.mkdir(exist_ok=True)))
    monkeypatch.setattr(sys, "argv", ["train.py", "m_option_b2", "--pairs", str(pairs),
                                      "--logs", "logs", "--out", str(out), "--device", "cpu"])
    train.main()
    assert saved == [out] and not (out / "stale.txt").exists()
    assert [h["validation_loss"] for h in json.loads((out / "history.json").read_text())] == [1.0, 2.0]


def test_binned_rules_are_proper_and_best_at_the_target():
    """Each rule's expected loss over the bins is least for the bin nearest the target."""
    digits = torch.arange(10)
    for rule in losses.BINNED_RULES:
        for target in (0.0, 0.33, 0.68, 1.0):
            scores = []
            for k in range(10):
                logits = torch.full((10,), -30.0)
                logits[k] = 30.0
                scores.append(losses.binned_loss(losses.binned_distribution(logits, digits),
                                                 target, rule).item())
            nearest = min(range(10), key=lambda k: abs(0.05 + 0.1 * k - target))
            assert scores.index(min(scores)) == nearest, (rule, target)


def test_spherical_conftuner_uses_its_rule(model_and_tokenizer, fake_logs):
    _, tokenizer = model_and_tokenizer
    assert {e["rule"] for e in builders.build("m_conftuner_bs", PAIRS, Path("logs"), tokenizer,
                                              0, IDS)} == {"spherical"}


def test_stacked_conftuner_reads_the_base_models_own_answers(model_and_tokenizer, fake_logs,
                                                             monkeypatch):
    """s_conftuner_b's start model is the (merged) base: its logs are base_stated_binned
    and base_option, and it does not warm-start from an adapter."""
    _, tokenizer = model_and_tokenizer
    read = []
    monkeypatch.setattr(builders, "log_in", lambda logs, kind, prefix="": read.append(kind) or kind)
    assert builders.build("s_conftuner_b", PAIRS, Path("logs"), tokenizer, 0, IDS)
    assert {"stated_binned", "option"} <= set(read) and "option_b2" not in read


def test_b2_loss_variants_use_their_rule(model_and_tokenizer, fake_logs):
    _, tokenizer = model_and_tokenizer
    loss = {v: {e["loss"] for e in builders.build(f"s_{v}", PAIRS, Path("logs"), tokenizer, 0, IDS)}
            for v in ("option_b2", "option_b2l", "option_b2s")}
    assert loss == {"option_b2": {"brier"}, "option_b2l": {"log"}, "option_b2s": {"spherical"}}


def test_spherical_is_best_when_sure_of_the_outcome():
    outcome = torch.tensor([0.0, 1.0, 0.0, 0.0])
    sure, spread = torch.tensor([0.0, 1.0, 0.0, 0.0]), torch.full((4,), 0.25)
    assert losses.spherical(sure, outcome) == pytest.approx(-1.0)
    assert losses.spherical(spread, outcome) > losses.spherical(sure, outcome)


def test_cosine_warms_up_then_decays_to_zero():
    from sft import tuning as tuning_
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0)
    schedule = tuning_.scheduler(optimizer, tuning_.Tuning(schedule="cosine", warmup=0.1), 100)
    rates = []
    for _ in range(100):
        rates.append(schedule.get_last_lr()[0])
        optimizer.step()
        schedule.step()
    assert rates[0] == pytest.approx(0.1) and max(rates) == pytest.approx(1.0)
    assert rates.index(max(rates)) == 9 and rates[-1] < 0.01


def test_class_weights_average_one_and_favour_rare_levels():
    from sft import tuning as tuning_
    def example(level):
        return {"kind": "codes", "levels": [3, 0, 1, 2],
                "target": [float(lv == level) for lv in (3, 0, 1, 2)]}
    train = [example(3)] * 6 + [example(0)] * 2 + [example(1)] + [example(2)]
    shares = tuning_.level_shares(train)
    assert shares == {0: 0.2, 1: 0.1, 2: 0.1, 3: 0.6}
    weighted = tuning_.apply([dict(e) for e in train], tuning_.Tuning(class_weights="sqrt"), shares)
    weights = [e["weight"] for e in weighted]
    assert sum(weights) / len(weights) == pytest.approx(1.0)
    assert weighted[-1]["weight"] / weighted[0]["weight"] == pytest.approx((0.6 / 0.1) ** 0.5)
    adjusted = tuning_.apply([dict(e) for e in train], tuning_.Tuning(logit_adjust=True), shares)
    assert adjusted[0]["logit_offsets"] == pytest.approx([math.log(s) for s in (0.6, 0.2, 0.1, 0.1)])


def test_a_sweep_run_checks_validation_as_asked_and_keeps_the_best(model_and_tokenizer, fake_logs,
                                                                  monkeypatch, tmp_path):
    """Two epochs of 3 examples, validation every 2: checks at 0, 2, the end of epoch 1,
    4 (2 into epoch 2), and its end; class weights, logit adjustment, clip and cosine on."""
    model, tokenizer = model_and_tokenizer
    pairs = tmp_path / "pairs.json"
    pairs.write_text(json.dumps({"articles": PAIRS + [dict(PAIRS[0], id="v0", split="validation")]}))
    monkeypatch.setattr(train, "load", lambda *a, **k: (model, tokenizer))
    monkeypatch.setattr(sources, "outcomes", lambda log: {"p0": "0", "p1": "3", "p2": "3", "v0": "1"})
    out = tmp_path / "m_option_b2__test"
    monkeypatch.setattr(sys, "argv", [
        "train.py", "m_option_b2__test", "--pairs", str(pairs), "--logs", "logs", "--out", str(out),
        "--device", "cpu", "--epochs", "2", "--accumulate", "2", "--eval-every", "2",
        "--schedule", "cosine", "--clip", "1.0", "--class-weights", "sqrt", "--logit-adjust"])
    train.main()
    history = json.loads((out / "history.json").read_text())
    assert [h["examples_seen"] for h in history] == [0, 2, 3, 4, 6]
    assert all("option_log_loss" in h and "option_accuracy" in h for h in history)
    assert (out / "adapter_config.json").exists() and any(h.get("kept") for h in history)


def test_pseudospherical_runs_through_the_log_loss_and_is_proper():
    outcome = torch.tensor([0.0, 1.0, 0.0, 0.0])
    p = torch.tensor([0.1, 0.5, 0.3, 0.1])
    near_log = losses.pseudospherical(p, outcome, 0.999)
    assert near_log == pytest.approx(-math.log(0.5), abs=0.01)
    assert losses.pseudospherical(p, outcome, 2.0) == pytest.approx(1 - 0.5 / p.norm().item(), abs=1e-5)


@pytest.mark.parametrize("beta", [0.1, 0.25, 0.5, 0.75, 0.9, 1.1, 1.5, 2.0, 3.0, 5.0])
def test_pseudospherical_is_proper_across_the_swept_exponents(beta):
    # The expected loss under p is least when reporting p itself.
    p = torch.tensor([0.1, 0.5, 0.3, 0.1])
    def expected(q):
        return sum(p[y] * losses.pseudospherical(q, torch.eye(4)[y], beta) for y in range(4))
    assert expected(p) < expected(torch.tensor([0.05, 0.6, 0.3, 0.05]))
    assert expected(p) < expected(torch.tensor([0.25, 0.25, 0.25, 0.25]))


def logit_gradient(loss_of_probabilities, logits: torch.Tensor) -> torch.Tensor:
    logits = logits.clone().requires_grad_(True)
    loss_of_probabilities(torch.softmax(logits, dim=-1)).backward()
    return logits.grad


def test_rank_weighted_is_the_log_loss_for_the_top_code_or_a_long_half_life():
    p = torch.tensor([0.1, 0.5, 0.3, 0.1])
    assert losses.rank_weighted(p, torch.eye(4)[1]) == pytest.approx(-math.log(0.5))
    assert losses.rank_weighted(p, torch.eye(4)[0], half_life=1e9) == pytest.approx(-math.log(0.1))


def test_rank_weighted_gradient_moves_mass_into_the_models_own_tail():
    """Outcome ranked 3rd of 4, half-life 1 (betas about 1, 1/2, 1/4): t = b3 e_y +
    (b1 - b2) p restricted below rank 1 + (b2 - b3) p restricted below rank 2."""
    logits = torch.tensor([0.0, 2.0, 1.0, -1.0])     # ranks: code 1, 2, 0, 3
    p = torch.softmax(logits, dim=-1)
    below_1 = p * torch.tensor([1.0, 0.0, 1.0, 1.0]); below_1 /= below_1.sum()
    below_2 = p * torch.tensor([1.0, 0.0, 0.0, 1.0]); below_2 /= below_2.sum()
    b1, b2, b3 = losses.rank_weights(3, 1.0)
    t = b3 * torch.eye(4)[0] + (b1 - b2) * below_1 + (b2 - b3) * below_2
    gradient = logit_gradient(lambda q: losses.rank_weighted(q, torch.eye(4)[0]), logits)
    assert gradient == pytest.approx(p - t, abs=1e-6)


def test_rank_weighted_is_proper_but_the_mass_version_is_not():
    truth = torch.tensor([0.5, 0.3, 0.15, 0.05])
    expected = lambda q: sum(truth[y] * losses.rank_weighted(q, torch.eye(4)[y]) for y in range(4))
    assert logit_gradient(expected, torch.log(truth)) == pytest.approx(torch.zeros(4), abs=1e-6)
    # A near-uniform forecast in reverse order (it beat the truth when the tail term
    # used the tail's mass rather than its mean), and random forecasts, all lose.
    reversed_flat = torch.tensor([0.2499, 0.2500, 0.2500, 0.2501])
    assert expected(reversed_flat) > expected(truth)
    torch.manual_seed(0)
    for _ in range(300):
        q = torch.distributions.Dirichlet(torch.ones(4)).sample()
        assert expected(q) >= expected(truth) - 1e-6


def test_noise_losses_reward_the_outcome():
    outcome = torch.eye(4)[2]
    good, bad = torch.tensor([0.1, 0.1, 0.7, 0.1]), torch.tensor([0.4, 0.3, 0.1, 0.2])
    for rule in ("rank", "rank2", "smooth", "gce", "focal"):
        assert losses.option_loss(good.log(), outcome, rule) < losses.option_loss(bad.log(), outcome, rule)
    assert losses.smoothed(outcome).tolist() == pytest.approx([0.025, 0.025, 0.925, 0.025])


def test_smoothed_ordinal_losses_use_the_cumulative_smoothed_level():
    # Level 2 of 0..3 smoothed by 0.1: thresholds Y<=0, Y<=1, Y<=2 have targets 0.025, 0.05, 0.975.
    logits = torch.tensor([0.3, -0.2, 1.1, 0.4])
    outcome = torch.eye(4)[2]
    cumulative = torch.tensor([0.025, 0.05, 0.975])
    cdf = logits.softmax(0).cumsum(0)[:-1]
    expected = -(cumulative * cdf.log() + (1 - cumulative) * (1 - cdf).log()).sum()
    assert losses.option_loss(logits, outcome, "thermometer_log_smooth") == pytest.approx(expected.item(), rel=1e-5)
    assert losses.option_loss(logits, outcome, "rps_smooth") == pytest.approx(
        ((cdf - cumulative) ** 2).sum().item(), rel=1e-5)
    # Shuffled letters: the same loss once the levels put them in order.
    order = [2, 0, 3, 1]
    shuffled = torch.empty(4)
    shuffled[[0, 1, 2, 3]] = logits[order]   # letter i shows level order[i]
    assert losses.option_loss(shuffled, torch.eye(4)[order.index(2)], "rps_smooth", order) == pytest.approx(
        ((cdf - cumulative) ** 2).sum().item(), rel=1e-5)


def test_label_noise_flips_the_same_pairs_to_the_same_wrong_level_every_epoch():
    from sft import tuning as tuning_
    def example(i, order):
        return {"kind": "codes", "pair_id": f"p{i}", "levels": order,
                "target": [float(lv == 3) for lv in order]}
    noise = tuning_.Tuning(label_noise=0.3)
    first = tuning_.apply([example(i, [3, 0, 1, 2]) for i in range(1000)], noise, {3: 1.0})
    second = tuning_.apply([example(i, [2, 1, 0, 3]) for i in range(1000)], noise, {3: 1.0})
    assert [tuning_.level_of(e) for e in first] == [tuning_.level_of(e) for e in second]
    flipped = sum(tuning_.level_of(e) != 3 for e in first)
    assert 250 < flipped < 350


def test_rank_and_noise_variants_use_their_rule(model_and_tokenizer, fake_logs):
    _, tokenizer = model_and_tokenizer
    loss = {v: {e["loss"] for e in builders.build(f"m_{v}", PAIRS, Path("logs"), tokenizer, 0, IDS)}
            for v in ("option_b2r", "option_b2r2", "option_b2ls", "option_b2g", "option_b2f")}
    assert loss == {"option_b2r": {"rank"}, "option_b2r2": {"rank2"}, "option_b2ls": {"smooth"},
                    "option_b2g": {"gce"}, "option_b2f": {"focal"}}


def test_text_terra_scores_terras_reply_where_it_agrees_with_jev(model_and_tokenizer, tmp_path):
    """Read from the real file (no fake_logs): one pair kept, the reply scored whole."""
    _, tokenizer = model_and_tokenizer
    (tmp_path / "terra_answers.json").write_text(json.dumps(
        {"p0": {"reasoning": "It says so.", "level": "3", "jev": "3", "tries": 1}}))
    built = builders.build("m_text_terra", PAIRS, tmp_path, tokenizer, 0, IDS)
    assert len(built) == 1
    reply = [t for t, l in zip(built[0]["input_ids"], built[0]["labels"]) if l != examples.IGNORED]
    assert tokenizer.decode(reply).startswith('{"reasoning":"It says so."')
    assert tokenizer.decode(reply).endswith('"3"}<|im_end|>')


def test_all_option_variants_use_one_answer_per_pair(model_and_tokenizer, tmp_path):
    _, tokenizer = model_and_tokenizer
    (tmp_path / "levels.json").write_text(json.dumps(dict.fromkeys(IDS, 2)))
    for variant in ("option_b2", *builders.B2_LOSSES):
        built = builders.build(variant, PAIRS, tmp_path, tokenizer, 0, IDS)
        assert len(built) == len(PAIRS)
        for example in built:
            assert example["target"] == [float(level == 2) for level in example["levels"]]


def test_observed_levels_need_no_logs(model_and_tokenizer, monkeypatch):
    """With the levels given, an option or P(True) variant reads no logs; target selection
    and encoding give what the one-step builder gave."""
    _, tokenizer = model_and_tokenizer
    levels = {"p0": "3", "p1": "0", "p2": "2"}

    def no_logs(*args, **kwargs):
        raise AssertionError("read a log")

    monkeypatch.setattr(sources, "training_levels", no_logs)
    for variant in ("option_b2l", "m_option_b2tlog", "p_true_b2"):
        built = builders.build(variant, PAIRS, None, tokenizer, 0, IDS, levels=levels)
        chosen = builders.option_targets(builders.plain(variant), PAIRS, levels)
        assert [t for _, t, _ in chosen] == [{"3": 1.0}, {"0": 1.0}, {"2": 1.0}]
        assert built == builders.encode(builders.plain(variant), chosen, tokenizer, random.Random(0))
    with pytest.raises(ValueError, match="needs --logs"):
        builders.build("text_terra", PAIRS, None, tokenizer, 0, IDS, levels=levels)


def test_a_runs_loss_settings_never_reach_another_run(model_and_tokenizer):
    """The pseudospherical exponent travels with the examples: the shared table is untouched."""
    _, tokenizer = model_and_tokenizer
    table = dict(losses.OPTION_LOSSES)
    levels = dict.fromkeys(IDS, "2")
    two = builders.build("option_b2p", PAIRS, None, tokenizer, 0, IDS, levels=levels, loss_params={"beta": 2.0})
    default = builders.build("option_b2p", PAIRS, None, tokenizer, 0, IDS, levels=levels)
    assert losses.OPTION_LOSSES == table
    logits = torch.tensor([0.3, -0.2, 1.1, 0.4])
    digits = torch.zeros(10, dtype=torch.long)
    for ex2, ex in zip(two, default):
        assert ex2["loss_params"] == {"beta": 2.0} and "loss_params" not in ex
        codes = torch.tensor(ex["code_ids"])
        full = torch.full((1, int(codes.max()) + 1), -1e4)
        full[0, codes] = logits
        p, target = logits.softmax(-1), torch.tensor(ex["target"])
        assert train.target_loss(full, ex2, digits)[0].item() == pytest.approx(losses.pseudospherical(p, target, 2.0).item())
        assert train.target_loss(full, ex, digits)[0].item() == pytest.approx(losses.pseudospherical(p, target).item())
