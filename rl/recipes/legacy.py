"""The earlier screen arm names ("rps50-shuffle", "terra100"), translated to ReasoningRun.

Names carry meaning only here, at two entry points:

    old commands     rl/screen.py's positional arm names and the job's SCREEN_ARMS
    archived logs    a config.json written before runs saved their settings

Everywhere else a run's name is an identifier: its settings come from its recipe.
"""
import re

from rl.recipes import ReasoningRun

ARM = re.compile(r"^(sft|sampled|(rps|rign|correct|terrapost|terra)([1-9][0-9]?|100))"
                 r"(-(shuffle|reverse|entropy|entropyrev|spread|spreadrev))?$")


def from_arm(arm: str, order: str = "curriculum", steps: int = 50, seed: int = 0, eval_draws: int = 2,
             lr: float = 1e-5) -> ReasoningRun:
    """The settings an earlier screen arm name meant. The name's order suffix overrides
    the command's --order: rps50-shuffle is shuffled even with --order curriculum."""
    match = ARM.match(arm)
    if not match:
        raise ValueError(f"unknown arm {arm}")
    kind = match.group(2) or match.group(1)
    share = int(match.group(3)) / 100 if match.group(3) else 0.
    reward = {"rps": "rps", "rign": "rign", "correct": "accuracy", "terra": "teacher",
              "terrapost": "teacher"}.get(kind)
    return ReasoningRun(answer_loss="rign", answer_prompt="direct" if kind in ("sft", "terra") else "after_rationale",
                        rationale_reward=reward, rationale_share=share, steps=steps,
                        batch_plan=match.group(5) or order, seed=seed, eval_draws=eval_draws, lr=lr)


def recipe_of(config: dict) -> ReasoningRun:
    """A run's settings from its config.json: the saved recipe, or for a run that predates
    recipes, its arm name read with the command's order, steps, seed, draws and rate."""
    if config.get("recipe"):
        return ReasoningRun(**config["recipe"])
    return from_arm(config["arm"], config.get("order", "curriculum"), int(config["steps"]), int(config["seed"]),
                    int(config.get("eval_draws", 2)), float(config.get("lr", 1e-5)))
