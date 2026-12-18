"""Step 3 of the reasoning report (README section 3): draw its figures (.png and .pdf in reports/).

    reasoning_orders   the orders role: methods by rows, batch orders by columns, random in each
    reasoning_grid     the grid role: rationale target by answer loss kept or not, both readouts
    gradient_mix       the shares role: the share sweep for the three rewards, PRDO at 0%,
                       after a rationale and straight from the options

Which runs appear, at which check, comes only from reports/reasoning_runs.csv, carried
into the two CSVs with each run's recipe: runs are placed by role and recipe (reward,
share, batch plan, seed), never by name, and every point and its interval come from the
run's selected check. Colours, labels and layout are here. A missing or ambiguous match
(two runs for one grid cell, a comparison at another check) stops the redraw.
Intervals are 95% paired bootstraps over pairs (analysis.screen_report.interval).

    python -m analysis.order_report               redraw from reports/reasoning_checks.csv and
                                                  reports/reasoning_comparisons.csv (CPU, no runs)
    python -m analysis.order_report --from-logs   recompute both CSVs from the selected runs first
                                                  (analysis.reasoning_runs, analysis.reasoning_compare)
"""
import argparse
import csv
from collections import defaultdict

import numpy as np

from analysis.reasoning_compare import CHECKS, COMPARISONS
from analysis.screen_report import CONTROL, GRID, INK, MUTED, REPORT

# Display only: how a batch plan, reward or method is labelled and coloured. Which runs
# appear where comes from reports/reasoning_runs.csv (their roles and recipes), not names.
ORDERS = [("curriculum", "Easy to hard", "#257de0"), ("reverse", "Hard to easy", "#f47230"),
          ("entropy", "Low to high entropy", "#00b894"), ("entropyrev", "High to low entropy", "#f2a600"),
          ("spread", "Low to high spread", "#ee7fac"), ("spreadrev", "High to low spread", "#6a4ce2"),
          ("shuffle", "Random", CONTROL)]
SHARE_NAMES = {"rps": "RLCD (RPS)", "rign": "RLCD (RIGN)", "accuracy": "RLVR (accuracy)"}
SHORT = {"rps": "RPS", "rign": "RIGN", "accuracy": "Accuracy", "teacher": "Terra"}
STYLE = {"font.family": "DejaVu Sans", "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False}


def number(value: str):
    return float(value) if value not in ("", None) else None


def percent(share: float) -> int:
    return round(share * 100)


def one_step(steps, what):
    """The single selected step of a figure's runs, or None if they differ."""
    steps = set(steps)
    if not steps:
        raise ValueError(f"no runs selected for {what}")
    return steps.pop() if len(steps) == 1 else None


class Screen:
    """The saved checks and comparisons, the selection they carry, and the drawing the figures share."""

    def __init__(self, checks=CHECKS, comparisons=COMPARISONS):
        self.checks = defaultdict(dict)    # key -> {(step, readout): row}
        self.runs = {}                     # key -> its selection and recipe
        selected = defaultdict(set)
        with open(checks) as f:
            for row in csv.DictReader(f):
                key = row["key"]
                self.checks[key][int(row["step"]), row["readout"]] = row
                if key == "start":
                    continue
                run = dict(roles=frozenset(row["roles"].split()), trains=row["trains"], steps=int(row["steps"]),
                           answer_prompt=row["answer_prompt"], reward=row["rationale_reward"] or None,
                           share=float(row["rationale_share"]), batch_plan=row["batch_plan"],
                           seed=int(row["seed"]))
                if self.runs.setdefault(key, run) != run:
                    raise ValueError(f"{key}: its check rows disagree on its selection or recipe")
                if row["selected"] == "yes":
                    selected[key].add(int(row["step"]))
        for key, run in self.runs.items():
            if len(selected[key]) != 1:
                raise ValueError(f"{key}: selected checks {sorted(selected[key]) or 'none'}, expected one")
            run["step"] = selected[key].pop()
            run["method"] = (run["reward"] if run["reward"] else
                             "sft" if run["answer_prompt"] == "direct" else "prdo")
        self.start_value = {kind: number(self.checks["start"][0, kind]["rign"]) for kind in ("option", "rationale")}
        self.arms = {k: sorted({s for s, _ in v}) for k, v in self.checks.items()   # key -> its check steps
                     if k != "start"}
        self.found = {}
        self.baselines = {}
        with open(comparisons) as f:
            for row in csv.DictReader(f):
                key = row["key"]
                if int(row["step"]) != self.runs[key]["step"]:
                    raise ValueError(f"{key}: a comparison at step {row['step']}, not its selected check")
                index = (row["comparison"], key, row["readout"], row["metric"], row["scaling"])
                if index in self.found:
                    raise ValueError(f"two comparisons for {index}")
                self.found[index] = tuple(number(row[c]) for c in ("estimate", "lo", "hi"))
                if row["baseline"] != "start":
                    base = (row["baseline"], int(row["baseline_step"]))
                    if base[0] not in self.runs or base[1] != self.runs[base[0]]["step"]:
                        raise ValueError(f"{key}: compared with {base}, not a selected check")
                    self.baselines[row["comparison"]] = self.baselines.get(row["comparison"], set()) | {base}

    def select(self, role, **want):
        """The keys of the runs in this role whose selection and recipe match want."""
        return [k for k, r in self.runs.items() if role in r["roles"] and all(r[f] == v for f, v in want.items())]

    def one(self, role, **want):
        found = self.select(role, **want)
        if len(found) != 1:
            raise ValueError(f"{role} {want}: expected one run, found {found or 'none'}")
        return found[0]

    def baseline(self, comparison):
        """The one (key, step) a comparison's rows were made against."""
        found = self.baselines.get(comparison, set())
        if len(found) != 1:
            raise ValueError(f"{comparison}: expected one baseline, found {sorted(found) or 'none'}")
        return next(iter(found))

    def value(self, key, step=None, kind=None, metric="rign"):
        """A run's mean score at a check (its selected check and trained readout by default)."""
        step = self.runs[key]["step"] if step is None else step
        row = self.checks[key].get((step, kind or self.runs[key]["trains"]))
        return None if row is None else number(row[metric])

    def curve(self, arm):
        steps = self.arms[arm]
        return steps, [self.value(arm, s) for s in steps]

    def change(self, key, metric="rign", kind=None, comparison="from_start", scaling="none"):
        """A saved paired difference (mean, low, high) at the run's selected check."""
        index = (comparison, key, kind or self.runs[key]["trains"], metric, scaling)
        if index not in self.found:
            raise ValueError(f"no saved comparison {index}")
        return self.found[index]


SHARES = (10, 25, 50, 75, 90, 100)


def save(fig, name):
    for suffix in (".png", ".pdf"):
        fig.savefig(REPORT.with_name(name).with_suffix(suffix), dpi=150)
    print("wrote", REPORT.with_name(name).with_suffix(".png"))


def order_cells(screen):
    """The orders role as a grid: one row per method and share (rationale methods by falling
    share, then PRDO, then SFT), one column per batch order other than random. Each cell holds
    that order's run and the row's random-order runs (one per seed) as its reference."""
    groups = defaultdict(list)
    for key in screen.select("orders"):
        run = screen.runs[key]
        if run["batch_plan"] not in dict((p, l) for p, l, _ in ORDERS):
            raise ValueError(f"{key}: no label for batch plan {run['batch_plan']}")
        groups[run["method"], run["share"]].append(key)
    rows = []
    for (method, share), keys in sorted(groups.items(),
                                        key=lambda g: (g[0][0] == "sft", g[0][0] == "prdo", -g[0][1], g[0][0])):
        by_order, random = {}, []
        for key in sorted(keys, key=lambda k: screen.runs[k]["seed"]):
            run = screen.runs[key]
            if run["batch_plan"] == "shuffle":
                random.append(key)
            elif run["seed"]:
                raise ValueError(f"orders: {key} is a second seed of a non-random order")
            elif run["batch_plan"] in by_order:
                raise ValueError(f"orders: two {method} {share:.0%} runs with {run['batch_plan']}")
            else:
                by_order[run["batch_plan"]] = key
        if not random:
            raise ValueError(f"orders: no random-order run for {method} {share:.0%}")
        label = ("SFT, no rationale" if method == "sft" else "PRDO" if method == "prdo"
                 else f"{SHORT[method]} {percent(share)}%")
        rows.append(dict(label=label, kind=screen.runs[keys[0]]["trains"], random=random, orders=by_order))
    return rows


def orders_figure(screen, plt):
    """Batch order as a grid: rows are methods, columns are orders, random order in every cell."""
    rows = order_cells(screen)
    columns = [(plan, label) for plan, label, _ in ORDERS if plan != "shuffle"]
    steps = one_step([screen.runs[k]["step"] for r in rows for k in [*r["random"], *r["orders"].values()]],
                     "orders")
    fig, axes = plt.subplots(len(rows), len(columns), figsize=(18, 3.1 * len(rows) + 2.2),
                             sharex=True, sharey="row", squeeze=False)
    fig.subplots_adjust(left=.085, right=.985, top=1 - 1.9 / (3.1 * len(rows) + 2.2), bottom=.07,
                        wspace=.08, hspace=.32)
    fig.text(.02, .985, "No batch order clearly beats random order", fontsize=18, weight="bold", color=INK, va="top")
    fig.text(.02, .948, f"Validation RIGN on 279 English pairs over {steps or 'the first'} steps from the screen start"
             " (lower is better): after a sampled rationale, except SFT (straight from the options).\n"
             "Coloured: the column's batch order. Grey: random order (dashed: a second seed). Dotted: the start."
             " Numbers: change from the start at the last step, 95% paired interval.",
             fontsize=11, color=MUTED, va="top")
    hue = dict((p, c) for p, _, c in ORDERS)

    def change(key):
        m, lo, hi = screen.change(key)
        return f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]"

    print(f"orders, change at step {steps}:")
    for r, row in enumerate(rows):
        for c, (plan, label) in enumerate(columns):
            ax = axes[r, c]
            ax.axhline(screen.start_value[row["kind"]], color=CONTROL, lw=1, ls=":", zorder=1)
            for seed, key in enumerate(row["random"]):
                s, v = screen.curve(key)
                ax.plot(s, v, color=CONTROL, lw=1.6, ls="--" if seed else "-", alpha=.8, zorder=2)
            key = row["orders"].get(plan)
            notes = [("random " + change(row["random"][0]), MUTED)]
            if key:
                s, v = screen.curve(key)
                ax.plot(s, v, color=hue[plan], lw=2.2, marker="o", ms=5, markeredgecolor="white",
                        markeredgewidth=1, zorder=3)
                notes.insert(0, (change(key), hue[plan]))
                print(f"  {row['label']:18} {label:22} {change(key)}   random {change(row['random'][0])}")
            else:
                ax.text(.5, .55, "not run", transform=ax.transAxes, ha="center", fontsize=10, color=MUTED)
            for i, (text, color) in enumerate(notes):
                ax.text(.97, .95 - .12 * i, text, transform=ax.transAxes, ha="right", va="top",
                        fontsize=8.5, color=color)
            ax.grid(axis="y", color=GRID, lw=.8)
            if r == 0:
                ax.set_title(label, fontsize=12, weight="bold", color=INK, pad=8)
            if r == len(rows) - 1:
                ax.set_xlabel("Training step")
            if c == 0:
                ax.set_ylabel(row["label"], fontsize=12, weight="bold", color=INK, labelpad=10)
        low, high = zip(*(ax.dataLim.intervaly for ax in axes[r]))
        low, high = min(low), max(high)
        axes[r, 0].set_ylim(low - .03, high + (high - low) * .4)   # headroom for the numbers
        last = max(screen.arms[row["random"][0]])
        axes[r, 0].set_xticks([x for x in (0, 10, 25, 50, 100, 150, 300) if x <= last])
    save(fig, "reasoning_orders")


def share_sweeps(screen, rewards):
    """The shares role as one sweep per reward: PRDO at 0%, then each share in order."""
    prdo = screen.one("shares", method="prdo")
    found = {}
    for k in rewards:
        keys = sorted(screen.select("shares", method=k), key=lambda key: screen.runs[key]["share"])
        shares = [percent(screen.runs[key]["share"]) for key in keys]
        if len(shares) != len(set(shares)):
            raise ValueError(f"shares: two {k} runs at one share")
        found[k] = [(0, prdo)] + list(zip(shares, keys))
    if other := set(screen.select("shares")) - {key for v in found.values() for _, key in v}:
        raise ValueError(f"shares: no sweep for {sorted(other)}")
    return found


def mix_figure(screen, plt):
    """The share sweep (shares role): accuracy, RIGN and RPS rewards, 0% being PRDO, read after
    a sampled rationale (top set, with rationale length) and straight from the options (bottom set)."""
    steps = one_step([screen.runs[k]["step"] for k in screen.select("shares")], "shares")
    fig = plt.figure(figsize=(15, 26))
    fig.text(.06, .982, "All three rewards perform worse without the answer loss",
             fontsize=18, weight="bold", color=INK)
    fig.text(.06, .957, f"{steps or 'Up to'} steps in random batch order from the screen start on the non-English pairs;"
             " validation on 279 English pairs.\nThe share is the reasoning share of the gradient"
             " norm; the rest is the RIGN answer loss. 0% is PRDO. Intervals: 95% paired bootstrap over pairs.\n"
             "Dashed: after temperature scaling, one temperature cross-fitted on two halves of the validation"
             " pairs to minimize that panel's loss.", fontsize=11.5, color=MUTED)
    top = fig.add_gridspec(2, 2, wspace=.25, hspace=.38, left=.08, right=.95, top=.89, bottom=.565)
    bottom = fig.add_gridspec(2, 2, wspace=.25, hspace=.38, left=.08, right=.95, top=.478, bottom=.06)
    after = [fig.add_subplot(top[i // 2, i % 2]) for i in range(4)]
    direct = [fig.add_subplot(bottom[i // 2, i % 2]) for i in range(3)]   # same places as above
    for y, text in ((.912, "After a sampled rationale"), (.512, "Straight from the options, with no rationale")):
        fig.text(.06, y, text, fontsize=15, weight="bold", color=INK)
    hues = {"accuracy": "#00b894", "rign": "#f47230", "rps": "#257de0"}
    names = {k: SHARE_NAMES[k] for k in hues}
    nudges = {"accuracy": -1.5, "rign": 0, "rps": 1.5}
    sweeps = share_sweeps(screen, hues)

    def sweep(k):
        return tuple(x for x, _ in sweeps[k]), [key for _, key in sweeps[k]]

    x = (0,) + SHARES
    panels = [("rign", "Validation RIGN", 1, True), ("log", "Validation log loss", 1, True),
              ("accuracy", "Validation accuracy (points)", 100, False)]
    for kind, axes in (("rationale", after), ("option", direct)):
        for ax, (metric, title, unit, ts) in zip(axes, panels):
            for k, hue in hues.items():
                xs, arms = sweep(k)
                nudge = nudges[k]
                if ts:
                    found = [screen.change(a, metric, kind, "from_start_scaled", "run") for a in arms]
                    ax.plot(xs, [f[0] * unit for f in found], color=hue, lw=1.5, ls="--",
                            marker="o", ms=5, markerfacecolor="white", markeredgecolor=hue, zorder=1.5)
                changes = [screen.change(a, metric, kind) for a in arms]
                ax.prdo = changes[0][0] * unit
                ax.plot(xs, [c[0] * unit for c in changes], color=hue, lw=2, zorder=2)
                for xi, (m, lo, hi) in zip(xs, changes):
                    ax.plot([xi + nudge] * 2, [lo * unit, hi * unit], color=hue, lw=1.5, alpha=.5,
                            solid_capstyle="round", zorder=1)
                    ax.plot(xi, m * unit, "o", ms=8, color=hue, markeredgecolor="white", markeredgewidth=1.5, zorder=3)
            ax.axhline(0, color=CONTROL, lw=1, ls=":", zorder=1)
            value = screen.value("start", 0, kind, metric) * unit
            ax.set_title(f"{title}: start {value:.3f}" if unit == 1 else f"{title}: start {value:.1f}%",
                         loc="left", fontsize=13, weight="bold", color=INK, pad=8)
            ax.set_ylabel("Change vs the start" + (" (higher is better)" if metric == "accuracy" else
                                                    " (lower is better)"))
    for a, d in zip(after, direct):   # one scale per metric, so the two readouts compare by eye
        lo, hi = zip(a.get_ylim(), d.get_ylim())
        for ax in (a, d):
            ax.set_ylim(min(lo), max(hi))
    tokens = after[3]
    def tokens_at(a, step=None):
        return screen.value(a, step, "rationale", "tokens")

    tokens.prdo = tokens_at(sweeps["accuracy"][0][1])
    for k, hue in hues.items():
        xs, arms = sweep(k)
        tokens.plot(xs, [tokens_at(a) for a in arms], color=hue, lw=2,
                    marker="o", ms=8, markeredgecolor="white", markeredgewidth=1.5)
    tokens.set_yscale("log")
    tokens.set_yticks([4, 8, 16, 32, 64, 128, 256, 512], ["4", "8", "16", "32", "64", "128", "256", "512"])
    tokens.minorticks_off()
    tokens.set_ylim(4, 520)
    tokens.axhline(np.mean([tokens_at(a, 0) for a in screen.select("shares")]),
                   color=CONTROL, lw=1, ls=":", zorder=1)
    tokens.set_ylabel("Mean rationale tokens")
    tokens.set_title("Rationale length (dotted: the start)", loc="left", fontsize=13, weight="bold", color=INK, pad=8)
    for ax in after + direct:
        ax.plot(0, ax.prdo, "o", ms=8, color=CONTROL, markeredgecolor="white",
                markeredgewidth=1.5, zorder=4)   # 0% is PRDO, shared by both rewards
        ax.set_xticks(x, ["0%\nPRDO"] + [f"{p}%" for p in SHARES])
        ax.set_xlabel("Reasoning share of the gradient")
        ax.grid(axis="y", color=GRID, lw=.8)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=h, lw=2, marker="o", ms=8, markeredgecolor="white") for h in hues.values()] + \
        [Line2D([], [], color=MUTED, lw=1.5, ls="--", marker="o", ms=5, markerfacecolor="white"),
         Line2D([], [], color=CONTROL, lw=0, marker="o", ms=8, markeredgecolor="white")]
    fig.legend(handles, [*names.values(), "Temperature-scaled", "PRDO (0%)"],
               loc="upper left", bbox_to_anchor=(.055, .943), ncol=5, frameon=False, labelcolor=INK, fontsize=11)
    save(fig, "gradient_mix")


GRID_ROWS = [  # method (from the recipe), display label
    ("sft", "Direct option SFT"), ("prdo", "PRDO"), ("accuracy", "RLVR (accuracy)"),
    ("rign", "RLCD (RIGN)"), ("rps", "RLCD (RPS)"), ("teacher", "Terra distillation"),
]
GRID_COLUMNS = ("With answer loss", "Without answer loss")


def grid_points(screen):
    """Each grid run's points: row by method, column by whether it kept the answer loss
    (a share below 100%), at its selected check, with the interval of that same check."""
    rows = {method: y for y, (method, _) in enumerate(GRID_ROWS)}
    cells, points = {}, []
    for key in screen.select("grid"):
        run = screen.runs[key]
        if run["method"] not in rows:
            raise ValueError(f"grid: no row for {key} ({run['method']})")
        cell = (rows[run["method"]], int(run["share"] == 1))
        if cell in cells:
            raise ValueError(f"grid: {cells[cell]} and {key} share a cell")
        cells[cell] = key
        for kind in ("rationale", "option"):
            change, lo, hi = screen.change(key, kind=kind)
            points.append(dict(key=key, row=cell[0], column=cell[1], kind=kind, step=run["step"],
                               value=screen.value(key, kind=kind), change=change, lo=lo, hi=hi))
    return points


def grid_figure(screen, plt):
    """The grid runs at their selected checks, with both evaluation prompts."""
    points = grid_points(screen)
    steps = one_step([p["step"] for p in points], "grid")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.4), sharey=True)
    fig.subplots_adjust(left=.17, right=.97, top=.76, bottom=.17, wspace=.08)
    fig.text(.5, .955, "Training the answer helps more than changing the rationale reward", ha="center",
             fontsize=16, weight="bold", color=INK)
    shown = f"All runs shown at step {steps}." if steps else "Each run shown at its selected check."
    fig.text(.5, .885, f"Validation RIGN on 279 English pairs, lower is better. {shown}"
             " Bars: 95% paired bootstrap of the change from the start.", ha="center", fontsize=10.5, color=MUTED)
    hues = {"rationale": "#257de0", "option": "#f47230"}
    for column, (ax, title) in enumerate(zip(axes, GRID_COLUMNS)):
        for kind in ("rationale", "option"):
            ax.axvline(screen.start_value[kind], color=hues[kind], lw=1, ls=":", alpha=.6)
        for point in sorted((p for p in points if p["column"] == column), key=lambda p: p["row"]):
            kind, y, value = point["kind"], point["row"], point["value"]
            off = -.13 if kind == "rationale" else .13
            change, lo, hi = point["change"], point["lo"], point["hi"]
            ax.plot([value + lo - change, value + hi - change], [y + off] * 2,
                    color=hues[kind], lw=2, alpha=.5, solid_capstyle="round")
            filled = kind == "rationale"
            ax.plot(value, y + off, "o", ms=8, color=hues[kind] if filled else "white",
                    markeredgecolor="white" if filled else hues[kind], markeredgewidth=1.5 if filled else 1.8,
                    zorder=3)
            ax.annotate(f"{value:.3f}", (value + hi - change, y + off), xytext=(5, 0),
                        textcoords="offset points",
                        va="center", fontsize=8.5, color=MUTED)
        ax.set_title(title, fontsize=13, weight="bold", color=INK, pad=10)
        for line in (1.5, 4.5):
            ax.axhline(line, color=MUTED, lw=1, ls="--")
        ax.grid(axis="x", color=GRID, lw=.8)
        ax.set_xlim(.555, .92)
        ax.set_xlabel("Validation RIGN")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(GRID_ROWS)), [r[1] for r in GRID_ROWS], fontsize=10.5, color=INK)
    axes[0].set_ylim(len(GRID_ROWS) - .5, -.5)
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color=hues["rationale"], marker="o", ms=8, lw=0, markeredgecolor="white"),
                Line2D([], [], color="white", marker="o", ms=8, lw=0, markeredgecolor=hues["option"],
                       markeredgewidth=1.8),
                Line2D([], [], color=MUTED, ls=":", lw=1.5)],
               ["After a rationale", "Direct answer", "Starting checkpoint"],
               loc="lower center", bbox_to_anchor=(.5, .0), ncol=3, frameon=False, labelcolor=INK, fontsize=10.5)
    axes[0].annotate("No rationale\nsupervision", (-.285, .5), xycoords=("axes fraction", "data"), ha="center", va="center",
                     rotation=90, fontsize=8, weight="bold", color=INK)
    axes[0].plot([-.245, -.245], [-.35, 1.35], color=MUTED, lw=1, transform=axes[0].get_yaxis_transform(),
                 clip_on=False)
    axes[1].annotate("No training without the answer loss", (.5, .5), xycoords=("axes fraction", "data"), ha="center", va="center",
                     fontsize=10, color=MUTED)
    save(fig, "reasoning_grid")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from-logs", action="store_true",
                        help="recompute the two CSVs from the runs in reports/reasoning_runs.csv first")
    args = parser.parse_args()
    if args.from_logs:
        from analysis import reasoning_compare
        reasoning_compare.main()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(STYLE)
    screen = Screen()
    orders_figure(screen, plt)
    mix_figure(screen, plt)
    grid_figure(screen, plt)


if __name__ == "__main__":
    main()
