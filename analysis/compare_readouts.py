"""Best raw results by elicitation method after English-only training.

No arguments redraw from reports/elicitation.csv. Its method, model and run columns are
the run list: --from-logs recomputes exactly those evaluations, so a newer run in the
archive changes nothing; --rescan picks the latest full evaluation of every checkpoint
instead (to add runs), and the CSV diff then shows what changed.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "reports" / "elicitation"
METHODS = {
    "option": "Token probabilities · A–D",
    "p_true": "Token probabilities · P(True)",
    "sampled": "Consistency sampling · 10 votes",
    "verbalized": "Verbalized · all levels",
    "stated_confidence": "Verbalized · top 1",
    "stated_binned": "Verbalized · top 1 (10 bins)",
}
METRICS = {"log_loss": "Log loss ↓", "accuracy": "Accuracy ↑", "rps": "RPS ↓"}
# These historical experiments needed more than a single level from the judge.
SOFT_TARGETS = {"m_option_b1", "m_option_b1c", "m_text_jev", "m_conftuner_bj"}
# The non-English SFT run and both continuations from its checkpoint.
NON_ENGLISH = {"m_option_b2l__other", "s_option_b2l__O", "s_rl_rlcr__Ocur"}


def included(model):
    """English-only MFHHD training, with one judge answer per pair."""
    # m_ and s_ are Qwen MFHHD runs, rl_ starts from base. Skip merged aliases.
    return (model.startswith(("m_", "s_", "rl_"))
            and not model.startswith(("s_base", "s_start"))
            and model not in SOFT_TARGETS and model not in NON_ENGLISH)


def sft_only(rows):
    """Exclude the RL job from both base (rl_) and SFT (s_rl_), including PRDO."""
    return [r for r in rows if not r["model"].startswith(("rl_", "s_rl_"))]


def metrics(gold, found):
    """Keep every gold pair. An unreadable reply gets uniform probabilities and no hit."""
    from analysis.analyze import rps

    y = np.array(list(gold.values()))
    p = np.full((len(gold), 4), 0.25)
    hits = 0
    for i, key in enumerate(gold):
        if key in found:
            target, p[i], answer = found[key]
            if target != y[i]:
                raise ValueError(f"Wrong gold level for {key}")
            hits += int(answer == target)
    if not found.keys() <= gold.keys() or (p < 0).any() or not np.allclose(p.sum(1), 1):
        raise ValueError("Invalid pair IDs or probabilities")
    # Same numerical floor as the option SFT comparison. RPS needs no clipping.
    q = p.clip(1e-6, 1)
    q /= q.sum(1, keepdims=True)
    return dict(parsed=len(found), log_loss=-np.log(q[np.arange(len(y)), y]).mean(),
                accuracy=hits / len(y), rps=rps(y, p).mean())


def collect(pins=None):
    """One full gold evaluation per trained MFHHD checkpoint and method, newest first; or,
    with pins ({(method, model): run}), exactly those evaluations."""
    from hedbench.headline_accuracy import gold_dataset
    from inspect_ai.log import read_eval_log

    from analysis import analyze, summary_table

    gold = {s.id: int(s.target) for s in gold_dataset(None)}
    seen = set()
    for path in sorted(summary_table.RUNS.glob("20*/out/eval/*/*/*.eval"), reverse=True):
        model, method = path.parts[-3:-1]
        if not included(model) or method not in METHODS or (model, method) in seen:
            continue
        if pins is not None and pins.get((method, model)) != summary_table.source_run(path):
            continue
        header = read_eval_log(path, header_only=True)
        if header.status != "success" or header.results.total_samples != len(gold):
            continue
        found = summary_table.cached(path, model, method, lambda: analyze.forecasts([path]))
        seen.add((model, method))
        yield dict(method=method, model=model, run=summary_table.source_run(path), **metrics(gold, found))
    if pins is not None and len(seen) != len(pins):
        missing = sorted(f"{m}/{k} ({pins[m, k]})" for m, k in pins.keys() - {(k, m) for m, k in seen})
        raise SystemExit(f"Pinned evaluations not found as full successful logs: {', '.join(missing)}")


def winners(rows):
    """Each metric gets its own winner, so the three entries can be different models."""
    best = {}
    for method in METHODS:
        group = [r for r in rows if r["method"] == method]
        for metric in METRICS:
            choose = max if metric == "accuracy" else min
            best[method, metric] = choose(group, key=lambda r: float(r[metric]))
    return best


# Short chart labels. The CSV retains the exact model names and run IDs.
NAMES = {
    "m_option_b2l__seed3": "Options · log loss, seed 3",
    "s_rl_rlcr__Lcur_nokl": "RLCR · curriculum",
    "m_text_terra": "Terra reasoning",
    "s_rl_prdo_log__L": "PRDO · log",
    "s_conftuner_bl__L": "Confidence bins · log loss",
    "s_conftuner_b": "Confidence bins · Brier loss",
    "s_option_b2s": "Options · spherical loss",
    "m_option_b2__r64": "Options · Brier loss, rank 64",
    "s_rl_rlvr__Lrlvr_nokl": "RLVR",
    "s_rl_doubt__Ldoubt_nokl": "Rewarding Doubt",
    "m_p_true_b2": "P(True) · Brier loss",
    "s_text_terra__L": "Options then Terra reasoning",
    "m_p_true_b2k": "P(True) · Brier loss with KL",
    "m_text_base": "Write probabilities",
    "s_rl_verbal__Lverbal_nokl": "Multi-answer RLCR",
    "s_rl_rlcr__Lnokl": "RLCR · Brier",
}


def draw(rows, scope, output):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    best = winners(rows)
    ink, muted, teal = "#142e40", "#465f72", "#006758"
    fig, ax = plt.subplots(figsize=(12.8, 7.5))
    fig.subplots_adjust(left=.04, right=.96, bottom=.108, top=.77)
    ax.set(xlim=(-1.22, 3), ylim=(6, 0))
    ax.axis("off")
    fig.text(.04, .907, f"Best results by elicitation method  ·  {scope}", fontsize=22, weight="bold", color=ink)
    fig.text(.04, .849, "Qwen3.5-2B    /    English-only training    /    1,000 MFHHD gold pairs    /    Raw probabilities",
             fontsize=12, color=muted)
    ax.text(-1.22, -.18, "Elicitation method", weight="bold", color=ink, fontsize=13)
    for i, (method, name) in enumerate(METHODS.items()):
        n = sum(row["method"] == method for row in rows)
        ax.text(-1.22, i + .43, name, va="center", fontsize=13, color=ink, weight="bold")
        ax.text(-1.22, i + .74, f"{n} checkpoints", va="center", fontsize=10.5, color=muted)
    for j, (metric, title) in enumerate(METRICS.items()):
        ax.text(j + .5, -.18, title, ha="center", fontsize=13, weight="bold", color=ink)
        values = [float(best[m, metric][metric]) for m in METHODS]
        top = max(values) if metric == "accuracy" else min(values)
        for i, (method, value) in enumerate(zip(METHODS, values)):
            model = best[method, metric]["model"]
            win = value == top
            shade = "#eff3f6" if i % 2 else "#e6eff3"
            ax.add_patch(Rectangle((j + .008, i + .025), .984, .95, lw=0, fc=teal if win else shade))
            label = f"{value:.1%}" if metric == "accuracy" else f"{value:.3f}"
            ax.text(j + .5, i + .4, label, ha="center", va="center", fontsize=17,
                    color="white" if win else ink, weight="bold")
            ax.text(j + .5, i + .747, NAMES.get(model, model), ha="center", va="center",
                    fontsize=10.5, color="white" if win else muted)
    fig.text(.04, .045, "Each cell names the training recipe that scored best for that metric. "
             "Dark green marks the best result in each column.", fontsize=11, color=muted)
    for ext in (".png", ".pdf"):
        fig.savefig(output.with_suffix(ext), dpi=160)
    plt.close(fig)


def stack_dots(x, gap):
    """Stack nearby scores vertically without changing their horizontal positions."""
    offsets = np.zeros(len(x))
    for i, value in enumerate(x):
        near = offsets[:i][abs(value - x[:i]) < gap]
        # Try the row center first, then alternate above and below.
        for j in range(len(near) + 1):
            lane = (j + 1) // 2 * (-1) ** j
            if lane not in near:
                offsets[i] = lane
                break
    return offsets


def draw_dots(rows, output):
    """Plot every evaluated checkpoint for each readout in the README."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    labels = {
        "option": "First-token probabilities",
        "p_true": "P(True)",
        "sampled": "Self-consistency",
        "verbalized": "Verbalized distribution",
        "stated_confidence": "Verbalized confidence",
        "stated_binned": "Binned confidence",
    }
    y = np.arange(len(labels))
    fig, axes = plt.subplots(1, len(METRICS), figsize=(10, 2.65), sharey=True)
    fig.subplots_adjust(left=.22, right=.98, top=.83, bottom=.15, wspace=.16)
    axes[0].set_yticks(y, labels.values(), fontsize=11, color="#142e40")
    axes[0].set_ylim(len(labels) - .5, -.5)
    for ax, (metric, title) in zip(axes, METRICS.items(), strict=True):
        if metric == "log_loss":
            ax.set_xscale("log")
            ticks = [1, 2, 4, 8]
            ax.set_xticks(ticks, ticks)
            ax.minorticks_off()
            title += " (log scale)"
        if metric == "accuracy":
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.margins(x=.055)
        for i, method in enumerate(labels):
            values = [float(r[metric]) for r in rows if r["method"] == method]
            ax.scatter(values, np.full(len(values), i), s=7, color="#195b83", alpha=.68,
                       linewidths=0, zorder=3)
        # Stack in display coordinates so the same spacing works on the log axis.
        height = ax.bbox.height / len(labels)
        gap = 3 * fig.dpi / 72
        for i, dots in enumerate(ax.collections):
            points = dots.get_offsets()
            x = ax.transData.transform(points)[:, 0]
            lane = stack_dots(x, gap)
            points[:, 1] = i + lane * min(gap / height, .40 / max(abs(lane).max(), 1))
            dots.set_offsets(points)
        ax.set_title(title, fontsize=11, weight="bold", color="#142e40", pad=7)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7)
        ax.tick_params(axis="x", labelsize=10, labelcolor="#465f72")
        ax.grid(axis="y", color="#d9e3e9")
        ax.grid(axis="x", color="#e3ebef", linestyle=":")
    fig.savefig(output, dpi=128)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-logs", action="store_true", help="recompute the CSV's evaluations from logs")
    parser.add_argument("--rescan", action="store_true", help="recompute from the latest evaluation of every checkpoint")
    args = parser.parse_args()
    if args.from_logs or args.rescan:
        pins = None
        if not args.rescan:
            with OUT.with_suffix(".csv").open() as f:
                pins = {(r["method"], r["model"]): r["run"] for r in csv.DictReader(f)}
        rows = sorted(collect(pins), key=lambda r: (r["method"], r["model"]))
        missing = METHODS.keys() - {r["method"] for r in rows}
        if missing:
            parser.error(f"No full evaluations for {', '.join(sorted(missing))}. Keeping the saved CSV.")
        with OUT.with_suffix(".csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    with OUT.with_suffix(".csv").open() as f:
        rows = [row for row in csv.DictReader(f) if included(row["model"])]
    supervised = sft_only(rows)
    draw_dots(supervised, OUT.with_name("elicitation_sft_dots.png"))


if __name__ == "__main__":
    main()
