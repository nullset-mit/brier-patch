"""Reasoning runs as settings, not names (rl/screen.py trains them).

A ReasoningRun names everything a screen arm varies. A study is a Python module here
(or anywhere importable) with RUNS, a dict of run name to ReasoningRun:

    from dataclasses import replace
    forecast = ReasoningRun(answer_loss="rign", rationale_reward="rps", rationale_share=0.50,
                            draws_per_pair=4, steps=300, batch_plan="nonenglish_300_seed0")
    RUNS = {"forecast": forecast, "correctness": replace(forecast, rationale_reward="accuracy")}

    python -m rl.recipes rl.recipes.forecast_vs_correctness   preview: every resolved setting,
                                                              marking those that differ

rl/screen.py saves each run's resolved settings in its config.json. The names of the
earlier screen arms ("rps50-shuffle", "terra100") mean something only in rl/recipes/legacy.py,
which translates them once, when an old command or a log without settings is read; a run's
name is otherwise only its identifier.
"""
import argparse
import importlib
import importlib.util
import re
from dataclasses import asdict, dataclass, fields

ANSWER_LOSSES = ("rign", "rps", "log", "brier")
PROMPTS = ("after_rationale", "direct")
REWARDS = (None, "rps", "rign", "accuracy", "teacher")
ORDERS = ("curriculum", "shuffle", "reverse", "entropy", "entropyrev", "spread", "spreadrev")


@dataclass(frozen=True)
class ReasoningRun:
    """One arm of the reasoning screen.

    answer_loss       the proper score on the four level probabilities (RIGN by default)
    answer_prompt     after_rationale: read after each sampled rationale (PRDO's readout);
                      direct: the A-D option prompt, nothing sampled (option SFT)
    rationale_reward  None (answer only), rps or rign (minus the loss of the readout after
                      each rationale), accuracy (its most likely level is right), or teacher
                      (next-token loss on Terra's rationale where Terra agreed)
    rationale_share   the rationale's part of the combined gradient norm, 0 to 1
    draws_per_pair    rationales sampled per training pair (after_rationale only)
    steps             optimizer steps, 8 pairs each
    batch_plan        a saved plan in rl/batch_plans/ (the same pairs in the same order for
                      every run naming it), or an order computed from the screen's prep:
                      curriculum, shuffle, reverse, entropy, entropyrev, spread, spreadrev
    seed              the shuffle order (computed plans) and the training rationales' seeds
    eval_draws        rationales per validation pair at each check (0: option readout only)
    lr                AdamW's learning rate
    """
    answer_loss: str = "rign"
    answer_prompt: str = "after_rationale"
    rationale_reward: str | None = None
    rationale_share: float = 0.0
    draws_per_pair: int = 4
    steps: int = 50
    batch_plan: str = "curriculum"
    seed: int = 0
    eval_draws: int = 2
    lr: float = 1e-5

    def __post_init__(self):
        problems = []
        if self.answer_loss not in ANSWER_LOSSES:
            problems.append(f"answer_loss must be one of {ANSWER_LOSSES}")
        if self.answer_prompt not in PROMPTS:
            problems.append(f"answer_prompt must be one of {PROMPTS}")
        if self.rationale_reward not in REWARDS:
            problems.append(f"rationale_reward must be one of {REWARDS}")
        if not 0 <= self.rationale_share <= 1:
            problems.append("rationale_share must be between 0 and 1")
        if (self.rationale_reward is None) != (self.rationale_share == 0):
            problems.append("a rationale_reward needs a positive rationale_share, and a share needs a reward")
        if self.answer_prompt == "direct" and self.rationale_reward not in (None, "teacher"):
            problems.append("the direct prompt samples no rationale to reward: use teacher or none")
        if self.answer_prompt == "after_rationale" and self.draws_per_pair < (2 if self.rationale_reward in
                                                                              ("rps", "rign", "accuracy") else 1):
            problems.append("RLOO needs at least two draws per pair")
        if self.steps < 1 or self.eval_draws < 0 or self.lr <= 0:
            problems.append("steps and lr must be positive, eval_draws nonnegative")
        if problems:
            raise ValueError("; ".join(problems))

    @property
    def computed_order(self) -> bool:
        """Whether batch_plan is an order computed from the prep (else a saved plan)."""
        return self.batch_plan in ORDERS

    @property
    def needs_teacher(self) -> bool:
        return self.rationale_reward == "teacher"


def load(spec: str) -> dict[str, ReasoningRun]:
    """A study's RUNS from its module: a name here (rl/recipes/NAME.py), else any importable module."""
    local = "." not in spec and importlib.util.find_spec(f"rl.recipes.{spec}") is not None
    module = importlib.import_module(f"rl.recipes.{spec}" if local else spec)
    runs = getattr(module, "RUNS", None)
    if not isinstance(runs, dict) or not runs or not all(isinstance(r, ReasoningRun) for r in runs.values()):
        raise ValueError(f"{spec} must define RUNS, a dict of names to ReasoningRun")
    for name in runs:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
            raise ValueError(f"run name {name!r}: letters, digits, _ . - only (it names a folder)")
    return runs


def preview(runs: dict[str, ReasoningRun]) -> str:
    """Every resolved setting of every run; a * marks a setting that differs between runs."""
    names = list(runs)
    width = max(len("setting"), *(len(f.name) for f in fields(ReasoningRun))) + 2
    cols = [max(len(n), *(len(repr(getattr(runs[n], f.name))) for f in fields(ReasoningRun))) for n in names]
    lines = ["  " + "setting".ljust(width) + "".join(n.ljust(c + 2) for n, c in zip(names, cols))]
    for f in fields(ReasoningRun):
        values = [repr(getattr(runs[n], f.name)) for n in names]
        mark = "*" if len(set(values)) > 1 else " "
        lines.append(f"{mark} " + f.name.ljust(width) + "".join(v.ljust(c + 2) for v, c in zip(values, cols)))
    return "\n".join(lines)


def resolved(run: ReasoningRun) -> dict:
    return asdict(run)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study", help="a module defining RUNS, e.g. rl.recipes.forecast_vs_correctness")
    args = parser.parse_args()
    print(preview(load(args.study)))


if __name__ == "__main__":
    main()
