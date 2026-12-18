"""The reasoning report's run loader and the screen's inputs, on synthetic logs (CPU, no model)."""
import json
import sys
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from analysis import reasoning_runs
from analysis.reasoning_runs import Arm
from rl import screen
from rl.recipes import ReasoningRun
from rl.recipes.legacy import from_arm, recipe_of

BATCHES = [[f"p{s}{i}" for i in range(2)] for s in range(4)]


def entries(steps):
    return [dict(step=s, ids=BATCHES[s - 1]) for s in steps]


@pytest.mark.parametrize("log, problem", [
    ([], "stops at step 0"),
    (entries([1, 2, 3]), "stops at step 3"),
    (entries([1, 2, 2, 3, 4]), "not 1, 2, 3"),
    (entries([1, 3, 2, 4]), "not 1, 2, 3"),
    (entries([1, 2]) + [dict(step=3, ids=BATCHES[0]), *entries([4])], "step 3 trained on other pairs"),
])
def test_a_training_log_must_cover_every_step_in_order(tmp_path, log, problem):
    (tmp_path / "train_log.jsonl").write_text("".join(json.dumps(e) + "\n" for e in log))
    config = dict(checks=[0, 2, 4, 10], batches=BATCHES)
    arm = Arm("run", "arm", 0, 4, 4, True, set())
    with pytest.raises(ValueError, match=problem):
        reasoning_runs._trained(arm, tmp_path, config)
    (tmp_path / "train_log.jsonl").write_text("".join(json.dumps(e) + "\n" for e in entries([1, 2, 3, 4])))
    assert reasoning_runs._trained(arm, tmp_path, config) == BATCHES


def test_the_selection_needs_one_sft_baseline(tmp_path):
    head = "run,arm,seed,steps,step,start,roles\n"
    (tmp_path / "a.csv").write_text(head + "r,rps50,0,50,50,yes,vs_sft\n")
    with pytest.raises(ValueError, match="exactly one sft_baseline"):
        reasoning_runs.selection(tmp_path / "a.csv")
    (tmp_path / "b.csv").write_text(head + "r,rps50,0,50,50,yes,vs_sft\nr,sft,0,50,50,yes,sft_baseline\n"
                                    "s,sft,1,50,50,yes,sft_baseline\n")
    with pytest.raises(ValueError, match="exactly one sft_baseline"):
        reasoning_runs.selection(tmp_path / "b.csv")
    (tmp_path / "c.csv").write_text(head + "r,sft,0,50,60,yes,orders\n")
    with pytest.raises(ValueError, match="outside its 50 steps"):
        reasoning_runs.selection(tmp_path / "c.csv")


def test_a_historical_name_and_an_explicit_recipe_are_the_same_run():
    old = dict(arm="rps50-shuffle", order="curriculum", steps=300, seed=0, eval_draws=4, lr=1e-5)
    explicit = ReasoningRun(rationale_reward="rps", rationale_share=.5, steps=300, batch_plan="shuffle", eval_draws=4)
    assert recipe_of(old) == explicit == recipe_of(dict(arm="banana", recipe=asdict(explicit), steps=300, seed=0))
    # The name's order suffix wins over the command's --order.
    assert from_arm("rps50-shuffle", "curriculum").batch_plan == "shuffle"
    assert from_arm("rps50", "reverse").batch_plan == "reverse"
    assert Arm("r", "banana", 0, 300, 300, True, set(), recipe=explicit).readout == "rationale"
    assert Arm("r", "rps50", 0, 300, 300, True, set(), recipe=from_arm("terra100")).readout == "option"


def test_warm_up_and_preflight_are_explicit_recipes():
    for name, recipe in screen.PREFLIGHT.items():
        assert from_arm(name, steps=2) == replace(recipe, steps=2)


@pytest.fixture
def plan_inputs(tmp_path, monkeypatch):
    train = [dict(id=f"t{i:02}", language="de" if i % 2 else "fr") for i in range(80)]
    targets = {p["id"]: i % 4 for i, p in enumerate(train)}
    prep = tmp_path / "prep"
    prep.mkdir()
    (prep / "difficulty.json").write_text(json.dumps({p["id"]: (i * 7) % 13 for i, p in enumerate(train)}))
    (prep / "warmup_ids.json").write_text(json.dumps(["t00", "t01"]))
    start = tmp_path / "sft"
    start.mkdir()
    (start / "adapter_config.json").write_text("{}")
    read = []

    def entropy(args, pairs):   # a stand-in readout: depends only on the pair
        read.append(sorted(p["id"] for p in pairs))
        return {p["id"]: (int(p["id"][1:]) * 5) % 17 / 10 for p in pairs}

    monkeypatch.setattr(screen, "answer_entropy", entropy)
    args = SimpleNamespace(entropy_start=start, spread=None, terra=None, prep=prep, dry_run=False, out=tmp_path)
    return args, train, targets, read


def test_entropy_runs_of_different_lengths_plan_as_they_would_alone(plan_inputs):
    args, train, targets, read = plan_inputs
    runs = {"short": ReasoningRun(steps=2, batch_plan="entropy"), "long": ReasoningRun(steps=6, batch_plan="entropy"),
            "rev": ReasoningRun(steps=3, batch_plan="entropyrev")}
    together = screen.resolve(args, runs, train, targets)
    assert len(read) == 1   # one readout for the union of their pairs
    for name, run in runs.items():
        assert screen.resolve(args, {name: run}, train, targets)[name] == together[name]


def test_a_renamed_recipe_trains_on_the_same_batches(plan_inputs):
    args, train, targets, _ = plan_inputs
    args.order, args.steps, args.seed, args.eval_draws, args.lr = "curriculum", 5, 0, 2, 1e-5
    old = screen.resolve(args, {"rps50-shuffle": screen.legacy(args, "rps50-shuffle")}, train, targets)
    new = screen.resolve(args, {"banana": ReasoningRun(rationale_reward="rps", rationale_share=.5, steps=5,
                                                       batch_plan="shuffle")}, train, targets)
    assert old["rps50-shuffle"] == new["banana"] and len(new["banana"]) == 5


def test_prep_has_no_dry_run(tmp_path, monkeypatch, capsys):
    pairs = [dict(id=f"t{i}", split="train", article="a", headline="h") for i in range(3)]
    valid = [dict(id="v0", split="validation", article="a", headline="h")]
    (tmp_path / "train.json").write_text(json.dumps({"articles": pairs}))
    (tmp_path / "valid.json").write_text(json.dumps({"articles": valid}))
    (tmp_path / "levels.json").write_text(json.dumps({p["id"]: 1 for p in pairs + valid}))

    def refuse(*args, **kwargs):
        raise AssertionError("loaded a model or trained")

    monkeypatch.setattr(screen, "load", refuse)
    monkeypatch.setattr(screen, "prep", refuse)
    monkeypatch.setattr(sys, "argv", ["screen.py", "prep", "--dry-run", "--train-pairs", str(tmp_path / "train.json"),
                                      "--valid-pairs", str(tmp_path / "valid.json"), "--levels",
                                      str(tmp_path / "levels.json"), "--start", str(tmp_path / "sft"),
                                      "--out", str(tmp_path / "out")])
    with pytest.raises(SystemExit):
        screen.main()
    assert "prep has no dry run" in capsys.readouterr().err and not (tmp_path / "out").exists()
