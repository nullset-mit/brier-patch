"""Step 2 of the reasoning report (README section 3): compare the selected checks.

Reads the runs analysis.reasoning_runs selects and verifies, and writes two small CSVs
that analysis.order_report draws from without the runs:

    reports/reasoning_checks.csv       each arm's mean scores at every check, by readout
                                       (key "start": the pooled starting checkpoint), with
                                       its selection (selected check, roles) and recipe
    reports/reasoning_comparisons.csv  paired differences with 95% bootstrap intervals, each
                                       naming both sides' run and check

Every score is per pair first: each of a pair's rationale draws is scored separately,
the scores are averaged within the pair, then the pairs are bootstrapped (5,000 draws,
seed 0; screen_report.interval). Comparison rows:

    from_start   an arm's selected check minus the pooled start, same readout, raw
    from_start_scaled   the same after cross-fitted temperature scaling of the arm only
                 (shares runs, both readouts, RIGN and log loss)
    vs_sft       an arm's selected check minus the SFT baseline's option readout
                 (scaling none: both raw; both: each side cross-fitted, minimizing RIGN)

train_pairs counts the distinct training pairs before the compared check, and
shared_train_pairs those it shares with the SFT baseline's. The historical SFT run (614
steps) drew other pairs than the 300-step runs, so a vs_sft difference reflects its
training data as well as its method (1,148 of 2,400 pairs shared with PRDO).

    python -m analysis.reasoning_compare      (needs ../runs/judge_training and labels/data)
"""
import csv

import numpy as np

from analysis import reasoning_runs
from analysis.screen_report import REPORT, interval, per_pair

CHECKS = REPORT.with_name("reasoning_checks.csv")
COMPARISONS = REPORT.with_name("reasoning_comparisons.csv")
METRICS = ("rign", "log", "rps", "accuracy")
READOUTS = ("option", "rationale")


RECIPE = ("answer_loss", "answer_prompt", "rationale_reward", "rationale_share", "draws_per_pair",
          "batch_plan", "seed", "eval_draws", "lr")


def scaled(rows, temperature):
    """The rows with each readout's probabilities raised to 1/temperature and renormalized."""
    out = []
    for row in rows:
        z = np.log(np.clip(np.array(row["readouts"][0], float), 1e-12, None)) / temperature
        q = np.exp(z - z.max())
        out.append({**row, "readouts": [list(q / q.sum())]})
    return out


def cross_fitted(rows, targets, metric):
    """Per-pair metric after two-fold cross-fitted temperature scaling: one temperature, fit on
    one half of the pairs (split within level) to minimize the metric, scores the other half."""
    from scipy.optimize import minimize_scalar

    ids = sorted({r["id"] for r in rows})
    rng = np.random.default_rng(0)
    fold = {}
    for level in sorted({targets[i] for i in ids}):
        members = [i for i in ids if targets[i] == level]
        rng.shuffle(members)
        fold.update({m: j % 2 for j, m in enumerate(members)})
    found = {}
    for held in (0, 1):
        fit = [r for r in rows if fold[r["id"]] != held]

        def loss(log_t):
            return np.mean([v[metric] for v in per_pair(scaled(fit, np.exp(log_t)), targets).values()])

        t = np.exp(minimize_scalar(loss, bounds=(-2, 2), method="bounded").x)
        found.update(per_pair(scaled([r for r in rows if fold[r["id"]] == held], t), targets))
    return found


def pooled_start(arms, targets) -> dict:
    """Per-pair scores of the start: every listed start arm's step-0 readouts pooled."""
    pool = [a for a in arms if a.start]
    return {kind: per_pair([r for a in pool for r in a.check(0)["readouts"][kind]], targets)
            for kind in READOUTS}


def mean(pairs: dict, metric: str) -> float:
    return float(np.mean([v[metric] for v in pairs.values()]))


def check_rows(arms, start, targets):
    blank = dict(selected="", roles="", trains="", steps="", **dict.fromkeys(RECIPE, ""))
    for kind in READOUTS:
        yield dict(key="start", run="pooled", arm="", step=0, readout=kind, pairs=len(start[kind]),
                   draws="", **{m: mean(start[kind], m) for m in METRICS}, tokens="", **blank)
    for arm in arms:
        selection = dict(roles=" ".join(sorted(arm.roles)), trains=arm.readout, steps=arm.steps,
                         **{f: "" if getattr(arm.recipe, f) is None else getattr(arm.recipe, f) for f in RECIPE})
        for check in arm.checks:
            for kind in READOUTS:
                rows = check["readouts"].get(kind)
                if not rows:
                    continue
                pairs = per_pair(rows, targets)
                yield dict(key=arm.key, run=arm.run, arm=arm.arm, step=check["step"], readout=kind,
                           pairs=len(pairs), draws=len(rows) // len(pairs),
                           **{m: mean(pairs, m) for m in METRICS},
                           tokens=check["rationale"]["tokens"] if kind == "rationale" else "",
                           selected="yes" if check["step"] == arm.step else "", **selection)


def comparison_rows(arms, start, targets):
    def row(comparison, arm, kind, metric, scaling, found, other=None):
        estimate, lo, hi = found
        seen = arm.pairs_seen()
        return dict(comparison=comparison, key=arm.key, run=arm.run, step=arm.step, readout=kind,
                    baseline=other.key if other else "start", baseline_run=other.run if other else "pooled",
                    baseline_step=other.step if other else 0,
                    metric=metric, scaling=scaling, estimate=float(estimate), lo=float(lo), hi=float(hi),
                    pairs=len(start[kind]), train_pairs=len(seen),
                    shared_train_pairs=len(seen & other.pairs_seen()) if other else "")

    for arm in arms:
        if not arm.roles & {"orders", "shares", "grid"}:
            continue
        for kind in READOUTS:
            rows = arm.check()["readouts"].get(kind)
            if not rows:
                continue
            pairs = per_pair(rows, targets)
            for metric in METRICS:
                yield row("from_start", arm, kind, metric, "none", interval(start[kind], pairs, metric))
            if "shares" in arm.roles:
                for metric in ("rign", "log"):
                    found = interval(start[kind], cross_fitted(rows, targets, metric), metric)
                    yield row("from_start_scaled", arm, kind, metric, "run", found)
    if not any("vs_sft" in a.roles for a in arms):
        return
    baseline = next(a for a in arms if "sft_baseline" in a.roles)   # reasoning_runs checked: exactly one
    options = baseline.check()["readouts"]["option"]
    sft, sft_scaled = per_pair(options, targets), cross_fitted(options, targets, "rign")
    for arm in arms:
        if "vs_sft" not in arm.roles:
            continue
        for kind in READOUTS:
            rows = arm.check()["readouts"][kind]
            yield row("vs_sft", arm, kind, "rign", "none", interval(sft, per_pair(rows, targets), "rign"),
                      baseline)
            yield row("vs_sft", arm, kind, "rign", "both",
                      interval(sft_scaled, cross_fitted(rows, targets, "rign"), "rign"), baseline)


def write(path, rows):
    rows = list(rows)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0] if rows else [], lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: repr(v) if isinstance(v, float) else v for k, v in row.items()} for row in rows)
    print("wrote", path, len(rows), "rows")


def main(arms=None, checks=CHECKS, comparisons=COMPARISONS, runs=reasoning_runs.RUNS):
    arms = reasoning_runs.load(arms, runs=runs)
    targets = reasoning_runs.targets()
    start = pooled_start(arms, targets)
    write(checks, check_rows(arms, start, targets))
    write(comparisons, comparison_rows(arms, start, targets))


if __name__ == "__main__":
    main()
