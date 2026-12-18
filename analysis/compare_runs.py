"""Compare new reasoning-screen runs with each other, leaving the published report alone.

Give run folders (each with out/screen/<name>/); every run in them is compared with the
baseline (--baseline NAME, default the first) at its last check, on both readouts:
the paired RIGN difference over the 279 validation pairs, with a 95% bootstrap interval,
and the runs' settings from their config.json (rl/recipes/legacy.recipe_of, as the report reads them). Runs that trained on
different pairs, or in a different order, are flagged: their difference is not only
their method's.

    python -m analysis.compare_runs ../runs/judge_training/RUN ... [--baseline forecast] [--out DIR]

Writes DIR/comparison.csv and DIR/comparison.png (default: the first run folder's out/).
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from analysis import reasoning_runs
from analysis.reasoning_compare import READOUTS
from analysis.screen_report import CONTROL, GRID, INK, MUTED, interval, per_pair
from rl.recipes import resolved


def arms_in(folders: list[Path]) -> list[reasoning_runs.Arm]:
    found = []
    for folder in folders:
        for config_path in sorted((folder / "out" / "screen").glob("*/config.json")):
            config = json.loads(config_path.read_text())
            found.append(reasoning_runs.Arm(folder.name, config["arm"], int(config["seed"]), int(config["steps"]),
                                            int(config["steps"]), False, set()))
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--baseline", help="the run the others are compared with (default: the first)")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    roots = {f.resolve().parent for f in args.folders}
    if len(roots) != 1:
        parser.error("the run folders must share a parent (runs/judge_training)")
    arms = reasoning_runs.load(arms_in(args.folders), runs=roots.pop())
    targets = reasoning_runs.targets()
    names = [a.arm for a in arms]
    if len(names) != len(set(names)):
        parser.error("two runs share a name; compare them in separate calls")
    base = next((a for a in arms if a.arm == (args.baseline or names[0])), None)
    if base is None:
        parser.error(f"no run named {args.baseline}")
    rows = []
    for arm in arms:
        same_batches = arm.trained == base.trained
        for kind in READOUTS:
            mine, theirs = arm.check()["readouts"].get(kind), base.check()["readouts"].get(kind)
            if not mine or not theirs:
                continue
            estimate, lo, hi = interval(per_pair(theirs, targets), per_pair(mine, targets), "rign")
            rows.append(dict(run=arm.run, name=arm.arm, step=arm.step, readout=kind, baseline=base.arm,
                             rign=float(np.mean([v["rign"] for v in per_pair(mine, targets).values()])),
                             difference=float(estimate), lo=float(lo), hi=float(hi), same_batches=same_batches,
                             settings=json.dumps(resolved(arm.recipe), sort_keys=True)))
            print(f"{arm.arm:24} {kind:9} RIGN {rows[-1]['rign']:.3f}  minus {base.arm}: "
                  f"{estimate:+.3f} [{lo:+.3f}, {hi:+.3f}]" + ("" if same_batches else "  (other batches)"))
    out = args.out or args.folders[0] / "out"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    draw(rows, out / "comparison.png")
    print("wrote", out / "comparison.csv", out / "comparison.png")


def draw(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hues = {"rationale": "#257de0", "option": "#f47230"}
    names = list(dict.fromkeys(r["name"] for r in rows))
    fig, ax = plt.subplots(figsize=(8, 1.2 + .55 * len(names)))
    for r in rows:
        y = names.index(r["name"]) + (-.12 if r["readout"] == "rationale" else .12)
        ax.plot([r["lo"], r["hi"]], [y, y], color=hues[r["readout"]], lw=2, alpha=.5)
        ax.plot(r["difference"], y, "o", ms=7, color=hues[r["readout"]] if r["readout"] == "rationale" else "white",
                markeredgecolor=hues[r["readout"]], markeredgewidth=1.6)
    ax.axvline(0, color=CONTROL, lw=1, ls=":")
    ax.set_yticks(range(len(names)), [n + ("" if all(r["same_batches"] for r in rows if r["name"] == n)
                                           else " (other batches)") for n in names], color=INK)
    ax.set_ylim(len(names) - .5, -.5)
    ax.grid(axis="x", color=GRID)
    ax.set_xlabel(f"Validation RIGN minus {rows[0]['baseline']}'s, 95% paired interval "
                  "(filled: after a rationale; hollow: direct)", color=MUTED)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
