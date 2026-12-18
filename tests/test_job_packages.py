"""Check that each GPU job can import its trainers with just the packages it ships."""

import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("job, modules", [
    ("judge_training", ["sft.train", "model.merge"]),
    ("rl_judge", ["rl.grpo", "rl.prdo", "rl.pilot", "rl.curriculum", "rl.screen", "rl.pair_features",
                  "rl.cross_readout", "rl.recipes.forecast_vs_correctness", "model.merge"]),
])
def test_staged_imports(tmp_path, job, modules):
    config = tomllib.loads((ROOT / "jobs" / job / "vastrun.toml").read_text())
    # vastrun flattens each shipped directory to its basename on the worker.
    for path in config["ship"]:
        if path.startswith("judge/"):
            src = ROOT / path.removeprefix("judge/")
            (tmp_path / src.name).symlink_to(src, target_is_directory=True)
    assert not (tmp_path / "analysis").exists()
    # The jobs ship judge/ alone: the experiment collection beside it is never needed.
    assert not any("judge_experiments" in path for path in config["ship"])
    subprocess.run([sys.executable, "-c", "import " + ", ".join(modules)], cwd=tmp_path, check=True)


def test_the_saved_batch_plans_ship_with_rl():
    config = tomllib.loads((ROOT / "jobs" / "rl_judge" / "vastrun.toml").read_text())
    assert "judge/rl" in config["ship"] and (ROOT / "rl" / "batch_plans" / "nonenglish_300_seed0.json").exists()
