"""The reasoning screen (rl/screen.py) and its recipes (rl/recipes): settings, batches,
and one short run of each kind on the tiny Qwen (JUDGE_TINY_MODEL), with a fake server."""
import json
import os
import sys
from dataclasses import replace

import pytest

from rl import curriculum, recipes
from rl.recipes import legacy
from rl.recipes import ReasoningRun

TINY = os.environ.get("JUDGE_TINY_MODEL")


@pytest.mark.parametrize("arm, expected", [
    ("sft", dict(answer_prompt="direct", rationale_reward=None, rationale_share=0.)),
    ("sampled-shuffle", dict(answer_prompt="after_rationale", rationale_reward=None, batch_plan="shuffle")),
    ("rps50", dict(rationale_reward="rps", rationale_share=.5, batch_plan="curriculum")),
    ("correct90-entropyrev", dict(rationale_reward="accuracy", rationale_share=.9, batch_plan="entropyrev")),
    ("terra100", dict(answer_prompt="direct", rationale_reward="teacher", rationale_share=1.)),
    ("terrapost50", dict(answer_prompt="after_rationale", rationale_reward="teacher", rationale_share=.5)),
])
def test_old_arm_names_translate_once(arm, expected):
    run = legacy.from_arm(arm, steps=300, seed=1, eval_draws=4)
    assert {k: getattr(run, k) for k in expected} == expected
    assert (run.answer_loss, run.steps, run.seed, run.eval_draws) == ("rign", 300, 1, 4)
    with pytest.raises(ValueError):
        legacy.from_arm("rps50-sideways")


@pytest.mark.parametrize("bad", [dict(rationale_reward="rps"), dict(rationale_share=.5),
                                 dict(answer_prompt="direct", rationale_reward="rps", rationale_share=.5),
                                 dict(rationale_reward="accuracy", rationale_share=.5, draws_per_pair=1),
                                 dict(answer_loss="hinge")])
def test_inconsistent_settings_are_refused(bad):
    with pytest.raises(ValueError):
        ReasoningRun(**bad)


def test_the_two_reward_example_changes_only_the_reward():
    runs = recipes.load("rl.recipes.forecast_vs_correctness")
    marked = [line.split()[1] for line in recipes.preview(runs).splitlines()[1:] if line.startswith("*")]
    assert marked == ["rationale_reward"]
    assert runs["forecast"] == replace(runs["correctness"], rationale_reward="rps")


def test_the_saved_plan_is_the_published_300_step_batches():
    plan = json.loads((curriculum.PLANS / "nonenglish_300_seed0.json").read_text())["batches"]
    assert len(plan) == 300 and {len(b) for b in plan} == {8}
    assert len({i for b in plan for i in b}) == 2400
    pairs = [{"id": i} for b in plan for i in b]
    assert [[p["id"] for p in b] for b in curriculum.load_plan("nonenglish_300_seed0", pairs, 10)] == plan[:10]
    with pytest.raises(ValueError):
        curriculum.load_plan("nonenglish_300_seed0", pairs[:-1])


def test_plan_excludes_the_warm_up_and_keeps_strata():
    pairs = [{"id": f"p{i}", "language": "de" if i % 2 else "fr"} for i in range(40)]
    levels = {p["id"]: str(i % 4) for i, p in enumerate(pairs)}
    difficulty = {p["id"]: (i * 7) % 11 for i, p in enumerate(pairs)}
    exclude = {"p0", "p1", "p2", "p3"}
    batches = curriculum.plan(pairs, difficulty, levels, 3, exclude, shuffle=0)
    used = [p["id"] for b in batches for p in b]
    assert len(used) == 24 == len(set(used)) and not set(used) & exclude
    assert curriculum.plan(pairs, difficulty, levels, 3, exclude, shuffle=0) == batches


@pytest.fixture
def screen_inputs(tmp_path, monkeypatch):
    if not TINY:
        pytest.skip("needs tiny Qwen (JUDGE_TINY_MODEL)")
    from elicitation import examples
    from model import vllm_rollouts
    from model.lora import load
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TINY)
    calls = []

    def fake_post(url, req):
        if not url.endswith("completions"):
            return {}
        calls.append(req["seed"])
        replies = [f"Reason {i}.</reasoning>" if i % 3 else "no closing tag" for i in range(req["n"])]
        return {"choices": [{"text": s, "token_ids": examples.token_ids(tok, s)} for s in replies]}

    monkeypatch.setattr(vllm_rollouts, "post", fake_post)
    train = [dict(id=f"t{i}", article=f"Prices rose {i}%.", headline="Prices up", split="train",
                  language="de" if i % 2 else "fr") for i in range(20)]
    valid = [dict(id=f"v{i}", article="The vote was delayed.", headline="Vote today", split="validation")
             for i in range(3)]
    levels = {p["id"]: i % 4 for i, p in enumerate(train + valid)}
    (tmp_path / "train.json").write_text(json.dumps({"articles": train}))
    (tmp_path / "valid.json").write_text(json.dumps({"articles": valid}))
    (tmp_path / "levels.json").write_text(json.dumps(levels))
    prep = tmp_path / "prep"
    prep.mkdir()
    (prep / "difficulty.json").write_text(json.dumps({p["id"]: i / 10 for i, p in enumerate(train)}))
    (prep / "warmup_ids.json").write_text(json.dumps(["t0", "t1"]))
    (tmp_path / "terra.json").write_text(json.dumps(
        {p["id"]: {"level": str(levels[p["id"]]), "reasoning": "Terra reasons."} for p in train[:10]}))
    model, _ = load(TINY, "cpu")
    model.save_pretrained(tmp_path / "start")
    plans = tmp_path / "plans"
    plans.mkdir()
    curriculum.save_plan(plans / "fixed.json", [train[2:10], train[10:18]])
    monkeypatch.setattr(curriculum, "PLANS", plans)

    def argv(*extra, out="out"):
        return ["screen.py", *extra, "--train-pairs", str(tmp_path / "train.json"),
                "--valid-pairs", str(tmp_path / "valid.json"), "--levels", str(tmp_path / "levels.json"),
                "--start", str(tmp_path / "start"), "--prep", str(prep), "--out", str(tmp_path / out),
                "--base", TINY, "--device", "cpu", "--terra", str(tmp_path / "terra.json")]
    return tmp_path, argv, calls


def test_arm_names_and_a_recipe_train_and_record_their_settings(screen_inputs, monkeypatch):
    from rl import screen

    tmp_path, argv, _ = screen_inputs
    monkeypatch.setattr(sys, "argv", argv("sft", "rps50-shuffle", "terra100", "terrapost50", "--steps", "1"))
    screen.main()
    for arm in ("sft", "rps50-shuffle", "terra100", "terrapost50"):
        config = json.loads((tmp_path / "out" / arm / "config.json").read_text())
        assert config["recipe"] == recipes.resolved(legacy.from_arm(arm, steps=1))
        steps = [json.loads(line)["step"] for line in (tmp_path / "out" / arm / "validation.jsonl").open()]
        assert steps == [0, 1]
        logged = json.loads((tmp_path / "out" / arm / "train_log.jsonl").read_text())
        assert logged["ids"] == config["batches"][0] and not {"t0", "t1"} & set(logged["ids"])
    assert json.loads((tmp_path / "out" / "terra100" / "train_log.jsonl").read_text())["taught"] > 0
    # A study module: same plan for both runs, only the reward differs.
    study = tmp_path / "study_two.py"
    study.write_text("from rl.recipes import ReasoningRun\nfrom dataclasses import replace\n"
                     "a = ReasoningRun(rationale_reward='rps', rationale_share=.5, steps=2, batch_plan='fixed')\n"
                     "RUNS = {'forecast': a, 'correctness': replace(a, rationale_reward='accuracy')}\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    out = tmp_path / "out2"
    monkeypatch.setattr(sys, "argv", argv("--recipe", "study_two", out="out2"))
    screen.main()
    logs = {name: [json.loads(line)["ids"] for line in (out / name / "train_log.jsonl").open()]
            for name in ("forecast", "correctness")}
    assert logs["forecast"] == logs["correctness"] == [[f"t{i}" for i in range(2, 10)], [f"t{i}" for i in range(10, 18)]]


def test_a_missing_input_stops_before_training(screen_inputs, monkeypatch, capsys):
    from rl import screen

    tmp_path, argv, _ = screen_inputs
    command = argv("terra100", "rps50-entropy", "--dry-run")
    command[command.index("--terra") + 1] = str(tmp_path / "absent.json")
    monkeypatch.setattr(sys, "argv", command)
    with pytest.raises(SystemExit) as stopped:
        screen.main()
    assert "Terra's rationales" in str(stopped.value) and "entropy order" in str(stopped.value)
    monkeypatch.setattr(sys, "argv", argv("rps50-shuffle", "sft", "--dry-run", "--steps", "2"))
    screen.main()
    printed = capsys.readouterr().out
    assert "rps50-shuffle shuffle plan:" in printed and not (tmp_path / "out").exists()
