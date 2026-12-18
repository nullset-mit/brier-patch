"""Per-pair metrics of a judge's readouts on HedBench's 1,000 gold pairs, with a temperature
and a bias per level fitted by two-fold cross-validation (analyze.py's folds), and a cache
of the per-pair predictions read from the evaluation logs. Used by compare_readouts.
"""

import os
import pickle
from pathlib import Path

import numpy as np
from scipy.special import log_softmax

from analysis import analyze

RUNS = analyze.WORKSPACE / "runs" / "judge_training"
REPORTS = Path(__file__).resolve().parents[1] / "reports"


def calibrated(y: np.ndarray, p: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """The probabilities after a temperature and level biases fitted on the other fold."""
    z = np.log(np.clip(p, 1e-6, 1))
    out = np.empty_like(z)
    for fold in (0, 1):
        held = folds == fold
        scale, bias = analyze.fit_temperature_and_bias(y[~held], z[~held])
        out[held] = np.exp(log_softmax(z[held] / scale + bias, axis=1))
    return out


def metrics(found: dict) -> dict:
    pairs = sorted(found, key=int)
    gold = {p: found[p][0] for p in pairs}
    y = np.array([gold[p] for p in pairs])
    p = np.array([found[p][1] for p in pairs])
    folds = analyze.two_folds(pairs, gold)
    q = calibrated(y, p, np.array([folds[x] for x in pairs]))
    raw = np.clip(p, 1e-6, 1)
    raw = raw / raw.sum(axis=1, keepdims=True)
    rows = np.arange(len(y))
    return {"accuracy": float(np.mean([found[x][2] == found[x][0] for x in pairs])),
            "log_loss": float(-np.log(q[rows, y]).mean()),
            "spherical": float((q[rows, y] / np.linalg.norm(q, axis=1)).mean()),
            "raw_log_loss": float(-np.log(raw[rows, y]).mean()),
            "raw_spherical": float((raw[rows, y] / np.linalg.norm(raw, axis=1)).mean()),
            "pairs": len(pairs)}


# The cache of each evaluation log's per-pair predictions: parsing an Inspect log takes 1-2 s
# (it rebuilds every sample), so a log is read once, ever; REFRESH=1 reads all again. The key
# names the source run and log file as well as the model and readout, so rerunning an
# evaluation under the same model name reads the new log instead of reusing the old one.
PREDICTIONS = Path(__file__).with_name("logs") / "predictions.pkl"
_cache: dict | None = None


def cached(path: Path, model: str, readout: str, read) -> dict:
    """The predictions in this log (run, model, readout, file) from the cache, else read() and
    remember them (only when found: a run still going is looked for again next time)."""
    global _cache
    if _cache is None:
        _cache = ({} if os.environ.get("REFRESH") or not PREDICTIONS.exists()
                  else pickle.loads(PREDICTIONS.read_bytes()))
    key = (source_run(path), model, readout, path.name)
    if key not in _cache:
        found = read()
        if not found:
            return {}
        _cache[key] = found
        PREDICTIONS.parent.mkdir(exist_ok=True)
        PREDICTIONS.write_bytes(pickle.dumps(_cache))
    return _cache[key]


def source_run(path: Path) -> str:
    """The run folder an evaluation log came from: RUNS/<run>/out/eval/<model>/<readout>/<file>."""
    return path.parents[4].name
