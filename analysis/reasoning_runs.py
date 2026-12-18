"""Step 1 of the reasoning report (README section 3): select the runs and read their checks.

reports/reasoning_runs.csv lists every run the report reads, one row per arm:

    run      the run folder under ../runs/judge_training
    arm      the name the run logged (rl/screen.py): an identifier only. Its settings come
             from config.json's recipe, or for older runs from rl/recipes/legacy.py
    seed, steps   the run's settings, checked against its config.json
    step     the selected check: every comparison and figure point uses this check
    start    yes: its step-0 check joins the pooled starting checkpoint
    roles    where it appears: orders, shares, vs_sft, sft_baseline (exactly one when
             any run is vs_sft), grid

This file is the only place runs, checkpoints and roles are chosen; to compare the SFT
baseline at another step, change its step here and recompute.

Only listed runs are read, so a new run changes nothing published until it is added
here. load() rejects a listed run with a missing check, validation pairs other than the
pinned 279, labels that disagree with the report's, an incomplete set of rationale
draws, or readouts that disagree with the scores the run recorded.

    python -m analysis.reasoning_runs        (check the listed runs; prints a summary)
"""
import csv
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from rl.recipes import ReasoningRun
from rl.recipes.legacy import recipe_of

JUDGE = Path(__file__).resolve().parents[1]
SELECTION = JUDGE / "reports" / "reasoning_runs.csv"
RUNS = JUDGE.parent / "runs" / "judge_training"
LEVELS = JUDGE / "labels" / "data" / "screen_levels.json"
# The 279 English validation pairs every check must read: their count and a hash of the
# sorted IDs, so a run validated on other pairs cannot join a comparison.
VALIDATION_PAIRS = 279
VALIDATION_HASH = "edba4a488792"
ROLES = {"orders", "shares", "vs_sft", "sft_baseline", "grid"}
# The readouts a role reads at the selected check ("trained": the one the run trains).
NEEDS = {"orders": {"trained"}, "shares": {"trained", "option", "rationale"}, "vs_sft": {"option", "rationale"},
         "sft_baseline": {"option"}, "grid": {"option", "rationale"}}


@dataclass
class Arm:
    run: str
    arm: str
    seed: int
    steps: int
    step: int
    start: bool
    roles: set
    checks: list = field(default_factory=list, repr=False)
    trained: list = field(default_factory=list, repr=False)   # each step's pair IDs, from train_log.jsonl
    recipe: ReasoningRun | None = None                        # from config.json (rl/recipes/legacy.recipe_of)

    @property
    def readout(self) -> str:
        """The readout the run trains: the option prompt's for direct runs, else after a rationale."""
        return "option" if self.recipe.answer_prompt == "direct" else "rationale"

    @property
    def key(self) -> str:
        """The report's name for the arm: a second seed adds @s<seed>, another length @<steps>."""
        return self.arm + (f"@s{self.seed}" if self.seed else "") + (f"@{self.steps}" if self.steps != 50 else "")

    def pairs_seen(self, step: int | None = None) -> set:
        """The distinct training pairs of the steps before the selected (or given) check."""
        step = self.step if step is None else step
        return {i for batch in self.trained[:step] for i in batch}

    def check(self, step: int | None = None) -> dict:
        step = self.step if step is None else step
        return next(c for c in self.checks if c["step"] == step)


def selection(path: Path = SELECTION) -> list[Arm]:
    """The listed arms, without their checks."""
    arms = []
    with path.open() as f:
        for row in csv.DictReader(f):
            roles = set(row["roles"].split())
            if roles - ROLES:
                raise ValueError(f"{row['run']}/{row['arm']}: unknown roles {roles - ROLES}")
            arms.append(Arm(row["run"], row["arm"], int(row["seed"]), int(row["steps"]), int(row["step"]),
                            row["start"] == "yes", roles))
    keys = [a.key for a in arms]
    if len(keys) != len(set(keys)):
        raise ValueError("two listed arms share a report name")
    baselines = [a.key for a in arms if "sft_baseline" in a.roles]
    if any("vs_sft" in a.roles for a in arms) and len(baselines) != 1:
        raise ValueError(f"vs_sft needs exactly one sft_baseline, found {baselines or 'none'}")
    for a in arms:
        if not 0 < a.step <= a.steps:
            raise ValueError(f"{a.run}/{a.arm}: step {a.step} is outside its {a.steps} steps")
    return arms


def id_hash(ids) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()[:12]


def targets(path: Path = LEVELS) -> dict[str, int]:
    return {k: int(v) for k, v in json.loads(path.read_text()).items()}


def _check_readouts(arm: Arm, check: dict, kind: str, draws: int, labels: dict) -> None:
    rows = check["readouts"][kind]
    counts = {}
    for row in rows:
        counts[row["id"]] = counts.get(row["id"], 0) + 1
    where = f"{arm.run}/{arm.arm} step {check['step']} {kind}"
    if len(counts) != VALIDATION_PAIRS or id_hash(counts) != VALIDATION_HASH:
        raise ValueError(f"{where}: not the pinned {VALIDATION_PAIRS} validation pairs")
    if set(counts.values()) != {draws}:
        raise ValueError(f"{where}: expected {draws} readouts per pair, found {sorted(set(counts.values()))}")
    for row in rows:
        p = np.asarray(row["readouts"][0], float)
        if p.shape != (4,) or not np.isfinite(p).all() or (p < 0).any() or not np.isclose(p.sum(), 1, atol=1e-4):
            raise ValueError(f"{where}: invalid readout for {row['id']}")
    recorded = check[kind]["thermometer_log"]
    found = rign(np.array([row["readouts"][0] for row in rows], float), [labels[row["id"]] for row in rows]).mean()
    if not np.isclose(found, recorded, rtol=1e-6, atol=1e-6):
        raise ValueError(f"{where}: readouts give RIGN {found:.6f}, the run recorded {recorded:.6f}")


def rign(p: np.ndarray, y) -> np.ndarray:
    """Each row's RIGN (thermometer log loss), as screen_report.per_pair computes it."""
    p = np.clip(p, 1e-38, None)
    p = p / p.sum(1, keepdims=True)
    cdf = np.clip(np.cumsum(p, 1)[:, :-1], 1e-38, 1 - 1e-16)
    hit = (np.arange(3)[None] >= np.asarray(y)[:, None]).astype(float)
    return -(hit * np.log(cdf) + (1 - hit) * np.log1p(-cdf)).sum(1)


def _trained(arm: Arm, folder: Path, config: dict) -> list[list[str]]:
    """Each step's pair IDs from train_log.jsonl: one entry per step, in order, through the
    run's last check, each the batch config.json planned for that step."""
    entries = [json.loads(line) for line in (folder / "train_log.jsonl").open()]
    last = max(s for s in config["checks"] if s <= arm.steps)
    where = f"{arm.run}/{arm.arm}"
    numbers = [e.get("step") for e in entries]
    if numbers != list(range(1, len(entries) + 1)):
        raise ValueError(f"{where}: train_log.jsonl steps are not 1, 2, 3, ... in order")
    if len(entries) < last:
        raise ValueError(f"{where}: train_log.jsonl stops at step {len(entries)}, before the check at {last}")
    planned = [list(map(str, b)) for b in config["batches"]]
    for e in entries:
        if e["step"] > len(planned) or list(map(str, e["ids"])) != planned[e["step"] - 1]:
            raise ValueError(f"{where}: step {e['step']} trained on other pairs than config.json planned")
    return [list(map(str, e["ids"])) for e in entries]


def load(arms: list[Arm] | None = None, runs: Path = RUNS, levels: Path = LEVELS) -> list[Arm]:
    """The listed arms with their checks, every check verified (see the module docstring)."""
    arms = selection() if arms is None else arms
    labels = targets(levels)
    for arm in arms:
        folder = runs / arm.run / "out" / "screen" / arm.arm
        config = json.loads((folder / "config.json").read_text())
        if (config["arm"], int(config["seed"]), int(config["steps"])) != (arm.arm, arm.seed, arm.steps):
            raise ValueError(f"{arm.run}/{arm.arm}: config.json disagrees with the selection")
        logged = json.loads((runs / arm.run / "out" / "logs" / "levels.json").read_text())
        if any(int(logged[k]) != labels[k] for k in logged if k in labels) or not set(labels) <= set(logged):
            raise ValueError(f"{arm.run}: its levels.json disagrees with {levels.name}")
        arm.recipe = recipe_of(config)
        if (arm.recipe.seed, arm.recipe.steps) != (arm.seed, arm.steps):
            raise ValueError(f"{arm.run}/{arm.arm}: its recipe disagrees with the selection")
        arm.checks = [json.loads(line) for line in (folder / "validation.jsonl").open()]
        arm.trained = _trained(arm, folder, config)
        steps = [c["step"] for c in arm.checks]
        # config.json lists the screen's whole schedule; a run checks the steps it reaches.
        expected = sorted(s for s in config["checks"] if s <= arm.steps)
        if steps != expected:
            raise ValueError(f"{arm.run}/{arm.arm}: checks {steps}, expected {expected}")
        if arm.step not in steps or (arm.start and steps[0] != 0):
            raise ValueError(f"{arm.run}/{arm.arm}: no check at step {arm.step}")
        for check in arm.checks:
            _check_readouts(arm, check, "option", 1, labels)
            if config["eval_draws"]:
                _check_readouts(arm, check, "rationale", int(config["eval_draws"]), labels)
        needed = {arm.readout if n == "trained" else n for role in arm.roles for n in NEEDS[role]}
        needed.add(arm.readout)
        if missing := {k for k in needed if not arm.check()["readouts"].get(k)}:
            raise ValueError(f"{arm.run}/{arm.arm}: no {', '.join(sorted(missing))} readout at step {arm.step}")
    return arms


def main():
    arms = load()
    start = [a for a in arms if a.start]
    print(f"{len(arms)} arms from {len({a.run for a in arms})} runs verified; {len(start)} join the start")
    for role in sorted(ROLES):
        print(f"  {role:13} {sum(role in a.roles for a in arms)}")


if __name__ == "__main__":
    main()
