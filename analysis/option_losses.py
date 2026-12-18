"""Plot accuracy vs log loss for nine English option SFT recipes from Qwen3.5-2B.

From judge/:

    python -m analysis.option_losses               redraw judge_option_losses_arrows.png from
                                                   reports/judge_option_losses.csv (CPU, no runs)
    python -m analysis.option_losses --from-logs   recompute the CSV from the nine gold evaluations
                                                   (RECIPES), then redraw

The arrows run from raw to temperature-scaled log loss at fixed accuracy.
"""
import argparse
import csv

import numpy as np

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

OUTPUT = Path(__file__).resolve().parents[1] / "reports" / "judge_option_losses"

# Fix the reference recipes before scoring. Different seeds and stacked adapters
# would change more than the loss in this comparison.
# Hue families: oranges for log, blues for Brier, greens for pseudospherical.
RECIPES = [
    # label, run, adapter, color, marker
    ("Log", "20261217-044228", "m_option_b2l__log", "#b5470f", "o"),
    ("Log + 7.5% smoothing", "20261221-014422", "m_option_b2ls", "#f0a860", "P"),
    ("RIGN", "20261221-014422", "m_option_b2tlog", "#e0730f", "D"),
    ("RIGN + 7.5% smoothing", "20261221-143544", "m_option_b2tlogs", "#d99a2b", "d"),
    ("Brier", "20261217-044223", "m_option_b2__base", "#1f4fa3", "^"),
    ("RPS", "20261221-014422", "m_option_b2rps", "#16708f", "s"),
    ("RPS + 7.5% smoothing", "20261221-143345", "m_option_b2rpss", "#6f9fe0", "X"),
    ("Boosting", "20261217-123522", "m_option_b2p__ps05", "#2f7a34", "h"),
    ("Spherical", "20261221-143544", "m_option_b2p__ps2", "#86b84a", "v"),
]
# Where each name goes on the arrow plot: anchor (raw, ts, mid or an x), alignment, offset in points.
LABELS = {
    "Log": ("mid", "center", (0, -11)),
    "Log + 7.5% smoothing": (.812, "left", (0, 13)),
    "RIGN": ("raw", "left", (8, 0)),
    "RIGN + 7.5% smoothing": ("mid", "center", (0, 11)),
    "Brier": ("mid", "center", (0, 11)),
    "RPS": ("mid", "center", (0, 11)),
    "RPS + 7.5% smoothing": ("ts", "right", (-2, -14)),
    "Boosting": ("mid", "center", (0, 11)),
    "Spherical": ("raw", "right", (0, -11)),
}


def per_pair(run, model, gold=None):
    """Per-pair raw and cross-fitted temperature-scaled log loss and correctness on the gold pairs."""
    from analysis import analyze
    paths = analyze.find([analyze.WORKSPACE / "runs" / "judge_training" / run / "out"], model, "option")
    found = analyze.forecasts(paths)
    labels = {i: item[0] for i, item in found.items()}
    if len(found) != 1000 or (gold is not None and labels != gold):
        raise ValueError(f"{model} does not cover the same 1,000 gold pairs")
    ids = sorted(labels, key=int)
    y = np.array([labels[i] for i in ids])
    fold = analyze.two_folds(ids, labels)
    folds = np.array([fold[i] for i in ids])
    p = np.stack([found[i][1] for i in ids])
    answers = np.array([found[i][2] for i in ids])
    if not np.isfinite(p).all() or not np.allclose(p[np.arange(len(p)), answers], p.max(1)):
        raise ValueError(f"Invalid option probabilities or answers for {model}")
    # Use the same floor as summary_table.metrics. Fitting a positive
    # temperature on the opposite fold preserves the order of the options.
    z = np.log(p.clip(1e-6, 1))
    scaled, temps = analyze.cross_validated_losses(y, z, folds)
    return labels, dict(raw=analyze.losses(y, z), ts=scaled, correct=(answers == y).astype(float),
                        temperatures=temps)


def collect():
    gold = None
    for name, run, model, _, _ in RECIPES:
        gold, pairs = per_pair(run, model, gold)
        temps = pairs["temperatures"]
        yield dict(loss=name, model=model, run=run, accuracy=pairs["correct"].mean(),
                   raw=pairs["raw"].mean(), ts=pairs["ts"].mean(),
                   temperature_0=temps[0], temperature_1=temps[1])


def plot_arrows(rows):
    """Draw raw → temperature-scaled loss at each model's exact accuracy."""
    ink, muted = "#182d40", "#4a6073"
    fig, ax = plt.subplots(figsize=(9.6, 5.5))
    fig.subplots_adjust(left=.112, right=.972, bottom=.215, top=.95)
    ax.set(xlim=(.76, .87), ylim=(64.9, 68.05), xticks=np.arange(.76, .871, .02),
           yticks=np.arange(65, 69))
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.set_xlabel("Log loss (nats)", fontsize=11, color=ink, labelpad=6)
    ax.set_ylabel("Accuracy", labelpad=6, fontsize=11, color=ink)
    ax.grid(color="#e3e9ee", lw=.8)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, labelsize=10, colors=muted)
    for row, (name, _, _, color, _) in zip(rows, RECIPES, strict=True):
        raw, ts, y = row["raw"], row["ts"], row["accuracy"] * 100
        # The short smoothing arrow is nested inside Brier at the same accuracy.
        short = name == "Log + 7.5% smoothing"
        if short:
            ax.plot([ts, raw], [y, y], color="white", lw=10, solid_capstyle="round", zorder=4)
        ax.annotate("", xy=(ts, y), xytext=(raw, y), zorder=5 if short else 3,
                    arrowprops=dict(arrowstyle="-|>,head_width=2.8,head_length=3.6",
                                    color=color, lw=1.6, mutation_scale=1,
                                    shrinkA=0, shrinkB=0, capstyle="butt"))
        ax.plot(raw, y, "o", ms=5.2, mfc="white", mec=color, mew=1.6,
                zorder=6 if short else 4)
        anchor, align, pad = LABELS[name]
        x = {"raw": raw, "ts": ts, "mid": (raw + ts) / 2}.get(anchor, anchor)
        pos = (x, y)
        ax.annotate(name, pos, xytext=pad, textcoords="offset points",
                    ha=align, va="center", fontsize=11, weight="bold", color=color,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1))
    out = OUTPUT.with_name(OUTPUT.name + "_arrows")
    fig.savefig(out.with_suffix(".png"), dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from-logs", action="store_true", help="recompute the CSV from the gold evaluations")
    args = parser.parse_args()
    path = OUTPUT.with_suffix(".csv")
    if args.from_logs:
        results = list(collect())
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=results[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(results)
    with path.open() as file:
        results = [{k: v if k in ("loss", "model", "run") else float(v) for k, v in row.items()}
                   for row in csv.DictReader(file)]
    if [r["loss"] for r in results] != [name for name, *_ in RECIPES]:
        raise SystemExit(f"{path.name} does not hold the nine RECIPES in order; rerun with --from-logs")
    plot_arrows(results)


if __name__ == "__main__":
    main()
