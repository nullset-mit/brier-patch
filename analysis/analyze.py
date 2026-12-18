"""Shared helpers for reading judge evaluations on HedBench's 1,000 gold MFHHD pairs:
finding a model's evaluation logs, reading per-pair forecasts, and the two-fold
temperature (and bias) fits. Used by option_losses, summary_table and compare_readouts.
"""

import sys
from pathlib import Path

import numpy as np
from inspect_ai.log import read_eval_log
from scipy.optimize import minimize
from scipy.special import log_softmax

WORKSPACE = Path(__file__).resolve().parents[2]   # judge/ sits beside hedbench/ and runs/
HEDBENCH = WORKSPACE / "hedbench"   # its analysis code and Jev's gold-pair logs, read only
REPORTS = Path(__file__).resolve().parents[1] / "reports"   # judge/reports: never into hedbench
sys.path.insert(0, str(HEDBENCH / "analysis"))
from log_loss_table import (  # noqa: E402,F401  (re-exported for option_losses and summary_table)
    cross_validated_losses,
    losses,
    two_folds,
)

JEV_LOGS = [HEDBENCH / "logs" / "judges" / name for name in ("jev_per25", "jev_rest900")]
LEVELS = 4


def forecasts(paths: list[Path]) -> dict[str, tuple[int, np.ndarray, int]]:
    """Each answered pair's (gold level, probabilities, answered level)."""
    found = {}
    for path in paths:
        for sample in read_eval_log(str(path)).samples or []:
            answer = sample.metadata["rubric_answers"]["reliability"]["answers"].get(
                "headline_accuracy")
            if answer is None:
                continue
            if answer.get("probabilities"):
                p = np.array([answer["probabilities"][str(k)] for k in range(LEVELS)], float)
            else:
                p = np.full(LEVELS, (1 - answer["confidence"]) / (LEVELS - 1))
                p[answer["level"]] = answer["confidence"]
            found[str(sample.id)] = (int(sample.target), p / p.sum(), int(answer["level"]))
    return found


def rps(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Ranked probability score of each pair (squared error of the cumulative distribution)."""
    outcome = np.cumsum(np.eye(LEVELS)[y], axis=1)[:, :-1]
    return ((np.cumsum(p, axis=1)[:, :-1] - outcome) ** 2).sum(axis=1)


def bias_losses(y: np.ndarray, z: np.ndarray, temperature: float, bias: np.ndarray) -> np.ndarray:
    """Each pair's log loss after scaling by 1/temperature and adding a bias per level."""
    return -log_softmax(z / temperature + bias, axis=1)[np.arange(len(y)), y]


def fit_temperature_and_bias(y: np.ndarray, z: np.ndarray,
                             temperature: bool = True) -> tuple[float, np.ndarray]:
    """The level biases (level 0's fixed at 0), and the temperature unless it is held
    at 1, minimising log loss."""
    def unpack(params: np.ndarray) -> tuple[float, np.ndarray]:
        scale = float(np.exp(params[0])) if temperature else 1.0
        return scale, np.concatenate([[0.0], params[1:]])

    def objective(params: np.ndarray) -> float:
        return bias_losses(y, z, *unpack(params)).mean()

    bounds = [(np.log(0.05), np.log(50)) if temperature else (0, 0)] + [(-10, 10)] * (LEVELS - 1)
    fitted = minimize(objective, np.zeros(LEVELS), method="L-BFGS-B", bounds=bounds)
    return unpack(fitted.x)


def finished(path: Path) -> bool:
    """Is this a whole, successfully finished log (not one being written or copied)?"""
    try:
        return read_eval_log(str(path), header_only=True).status == "success"
    except Exception:  # noqa: BLE001  (a half-copied file: no central directory)
        return False


def find(outs: list[Path], model: str, method: str) -> list[Path]:
    """The model's logs for this method from the first run folder that has finished ones."""
    for out in outs:
        paths = [p for p in sorted((out / "eval" / model / method).glob("*.eval")) if finished(p)]
        if paths:
            return paths
    return []
