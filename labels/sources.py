"""Read training pairs, labels and any teacher replies a particular experiment needs.

Start with training_levels(logs). The simplest input is levels.json, a mapping
from pair IDs to one level each. Historical runs read the same labels from
Jev's Inspect logs. split_pairs reads one split of a pairs file, and
teacher_rationales a teacher's reasoning where it agrees with the label. Other
readers recover the model's own replies and probabilities for experiments such
as ConfTuner and text SFT.
"""

import json
from pathlib import Path

from inspect_ai.log import read_eval_log

GROUP, NAME = "reliability", "headline_accuracy"


def answers_by_pair(logs: Path) -> dict[str, dict]:
    """Each pair's stored answers for the group ({"answers", "diagnostics", ...}),
    from every log in a directory (or one log file)."""
    paths = sorted(logs.glob("*.eval")) if logs.is_dir() else [logs]
    found = {}
    for path in paths:
        for s in read_eval_log(str(path)).samples or []:
            found[str(s.id)] = s.metadata["rubric_answers"][GROUP]
    return found


def training_levels(logs: Path) -> dict[str, str]:
    """Read one answer per pair from levels.json, or the original Inspect logs."""
    path = logs / "levels.json"
    return outcomes(path if path.exists() else logs / "jev")


def answer_file(path: Path) -> dict[str, str]:
    """An ID-to-level JSON object. Accept integers and their string representations."""
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or any(str(y) not in {"0", "1", "2", "3"} for y in data.values()):
        raise ValueError(f"{path} must map pair IDs to a single level 0, 1, 2 or 3")
    return {key: str(y) for key, y in data.items()}


def split_pairs(path: Path, split: str, levels: dict) -> list[dict]:
    """The pairs of one split ("train" or "validation") that have a level, in file order."""
    rows = json.loads(path.read_text())["articles"]
    return [p for p in rows if p["split"] == split and p["id"] in levels]


def teacher_rationales(path: Path, levels: dict, ids=None) -> dict[str, str]:
    """A teacher's reasoning by pair (labels.terra_reasoning's JSON: {"level", "reasoning"}),
    kept only where the teacher's level is the pair's label; ids limits the pairs."""
    found = json.loads(path.read_text())
    return {k: t["reasoning"] for k, t in found.items()
            if (ids is None or k in ids) and k in levels and str(t["level"]) == str(levels[k])}


def outcomes(log: Path) -> dict[str, str]:
    """Read hard levels from a JSON file or Inspect log, preserving historical rounding."""
    if log.suffix == ".json":
        return answer_file(log)
    found = {}
    for pair, stored in answers_by_pair(log).items():
        answer = stored["answers"].get(NAME)
        if answer:
            # Preserve the historical rounded score when both fields exist.
            if answer.get("score") is not None:
                found[pair] = str(int(answer["score"] + 0.5))
            elif str(answer.get("level")) in {"0", "1", "2", "3"}:
                found[pair] = str(answer["level"])
    return found


def distributions(log: Path) -> dict[str, dict[str, float]]:
    """Each answered pair's probability for each level (vote shares, or option probabilities)."""
    found = {}
    for pair, stored in answers_by_pair(log).items():
        answer = stored["answers"].get(NAME)
        if answer and answer.get("probabilities"):
            found[pair] = answer["probabilities"]
    return found


def replies(log: Path, *keys: str, answered_only: bool = True) -> dict[str, list[str]]:
    """The raw replies logged under these diagnostics keys, for pairs that have them all
    (verbalized: "reply"; stated confidence: "answer_reply", "confidence_reply").
    answered_only=False keeps replies that gave no readable answer too."""
    found = {}
    for pair, stored in answers_by_pair(log).items():
        diagnostics = stored.get("diagnostics") or {}
        answered = stored["answers"].get(NAME) or not answered_only
        if answered and all(diagnostics.get(k) for k in keys):
            found[pair] = [diagnostics[k] for k in keys]
    return found


def answered_levels(log: Path) -> dict[str, str]:
    """The level each pair's answer gave (stated confidence's first turn)."""
    found = {}
    for pair, stored in answers_by_pair(log).items():
        answer = stored["answers"].get(NAME)
        if answer and answer.get("level") is not None:
            found[pair] = str(answer["level"])
    return found
