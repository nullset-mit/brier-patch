"""Shared pieces for the reasoning report (analysis.reasoning_compare, analysis.order_report):
per-pair RIGN, log loss, RPS and accuracy, the paired bootstrap interval, and the figure colours.
"""
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

REPORT = Path(__file__).resolve().parents[1] / "reports" / "reasoning_grid.png"   # names the folder
LEVELS = 4


def per_pair(rows: list[dict], targets: dict) -> dict[str, dict[str, float]]:
    """Mean RIGN, log loss, RPS and accuracy of each pair's readouts."""
    sums = defaultdict(lambda: defaultdict(float))
    counts = defaultdict(int)
    for row in rows:
        y, p = targets[row["id"]], np.clip(np.array(row["readouts"][0], float), 1e-38, None)
        p = p / p.sum()
        cdf, hit = np.cumsum(p)[:-1], (np.arange(LEVELS - 1) >= y).astype(float)
        cdf = np.clip(cdf, 1e-38, 1 - 1e-16)
        found = sums[row["id"]]
        found["rign"] += -(hit * np.log(cdf) + (1 - hit) * np.log1p(-cdf)).sum()
        found["log"] += -math.log(p[y])
        found["rps"] += ((cdf - hit) ** 2).sum()
        found["accuracy"] += float(p.argmax() == y)
        found["forced"] += float(row["forced"][0])
        counts[row["id"]] += 1
    return {k: {m: v / counts[k] for m, v in found.items()} for k, found in sums.items()}


def interval(a: dict, b: dict, metric: str, draws: int = 5000, seed: int = 0):
    """Mean of b minus a over shared pairs, with a 95% paired bootstrap interval."""
    keys = sorted(set(a) & set(b))
    diff = np.array([b[k][metric] - a[k][metric] for k in keys])
    boot = np.random.default_rng(seed).choice(diff, (draws, len(diff))).mean(1)
    return diff.mean(), *np.percentile(boot, [2.5, 97.5])


INK, MUTED, GRID, CONTROL = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#8a8a8a"
