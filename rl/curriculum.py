"""An easy-to-hard order for one pass over the training pairs (grpo.py --curriculum).

Difficulty is how surprised the starting judge is by Jev's level: the negative
log probability its option probabilities give Jev's rounded level, measured once
before RL (training pairs only). Within each of the four levels the pairs are split
into thirds (easy, medium, hard), so the level mix stays the same throughout. The
pass then runs in three phases that draw on the thirds in these shares:

    phase    easy   medium   hard
    first    0.6    0.3      0.1
    middle   0.3    0.4      0.3
    last     0.1    0.3      0.6

Every pair is used exactly once; order within a phase is random.

sorted_order is the plain alternative: every pair in order of increasing difficulty
(ties in random order, pairs without a difficulty last), the level mix left to vary.

The reasoning screen's batches (rl/screen.py) come from plan(): evenly spaced pairs from
each level and language, excluding the warm-up's, in an easy-to-hard, shuffled, reversed
or keyed order. A batch plan saved with save_plan (rl/batch_plans/) fixes those batches
for every run that names it, so two methods train on the same pairs in the same order.

    python -m rl.curriculum OPTION_LOG JEV_LOG OUT.json    (the difficulty of each pair)
"""

import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from labels import sources

PHASES = [(0.6, 0.3, 0.1), (0.3, 0.4, 0.3), (0.1, 0.3, 0.6)]
SIZE = 8                      # pairs per step in the reasoning screen and pilot
PLANS = Path(__file__).with_name("batch_plans")


def level_counts(pairs: list[dict], outcome: dict) -> dict:
    """How much of this batch comes from each training level?"""
    return dict(Counter(outcome[p["id"]] for p in pairs))


def stratify(pairs: list[dict], outcome: dict) -> list[dict]:
    """Interleave levels without changing their frequencies or within-level order.

    Spread each level evenly across a pass. For example, the three examples
    of a rare level get positions 1/6, 3/6 and 5/6, then we merge the lists.
    """
    groups = defaultdict(list)
    for pair in pairs:
        groups[outcome[pair["id"]]].append(pair)
    positions = [((i + 0.5) / len(group), pair)
                 for group in groups.values() for i, pair in enumerate(group)]
    return [pair for _, pair in sorted(positions, key=lambda item: item[0])]


def batches(pairs: list[dict], size: int, seed: int, steps: int, stratify_by: dict | None = None):
    """steps batches of `size` pairs: shuffled passes over the pairs, each pair once per
    pass (a pass's last batch may be smaller); steps 0 is one pass."""
    if not pairs or size < 1 or steps < 0:
        raise ValueError("need training pairs, a positive batch size and nonnegative steps")
    rng = random.Random(seed)
    per_pass = -(-len(pairs) // size)
    steps = steps or per_pass
    made = 0
    while made < steps:
        order = pairs[:]
        rng.shuffle(order)
        if stratify_by is not None:
            order = stratify(order, stratify_by)
        for start in range(0, len(order), size):
            if made == steps:
                return
            made += 1
            yield order[start: start + size]


def unused_batches(pairs: list, steps: int, offset: int, seed: int, size: int = SIZE) -> list:
    """steps batches of one shuffled pass, skipping the first offset (those a starting
    adapter trained on), with no second pass (the pilot's plan)."""
    found = list(batches(pairs, size, seed, 0))
    if offset < 0 or steps < 1 or offset + steps > len(found):
        raise ValueError("need enough unused batches in the first pass")
    return found[offset:offset + steps]


def stratum(pair: dict, levels: dict) -> str:
    return f'{levels[pair["id"]]}/{pair.get("language", "en")}'


def evenly(items: list, n: int) -> list:
    """n items at evenly spaced positions, keeping their order."""
    return [items[int((i + .5) * len(items) / n)] for i in range(n)]


def plan(pairs: list[dict], difficulty: dict, levels: dict, steps: int, exclude: set,
         shuffle: int | None = None, reverse: bool = False,
         key: dict | None = None, size: int = SIZE) -> list[list[dict]]:
    """steps batches of size: evenly spaced through each stratum's difficulty order, interleaved.
    exclude: pairs never to use (the warm-up's). With a shuffle seed, the same pairs in a
    random order within each level (levels still spread evenly over the pass): the control
    for the easy-to-hard order. reverse: the curriculum's batches hard to easy. key: the
    same pairs ordered by key within each level and language (the entropy orders),
    instead of by difficulty."""
    pool = [p for p in pairs if p["id"] not in exclude and p["id"] in difficulty]
    need = steps * size
    if need > len(pool):
        raise ValueError(f"the screen needs {need} pairs and has {len(pool)}")
    groups = defaultdict(list)
    for p in sorted(pool, key=lambda p: (difficulty[p["id"]], p["id"])):
        groups[stratum(p, levels)].append(p)
    # Largest remainder, so the strata keep their shares and the total is exact.
    quota = {k: len(g) * need / len(pool) for k, g in groups.items()}
    counts = {k: int(q) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: counts[k] - quota[k])[:need - sum(counts.values())]:
        counts[k] += 1
    chosen = [p for k, g in sorted(groups.items()) for p in evenly(g, counts[k]) if counts[k]]
    # Languages interleaved within each level, then the levels interleaved: each level is
    # spread evenly over the pass, and stays in order of difficulty within each language.
    language = {p["id"]: p.get("language", "en") for p in chosen}
    rng = random.Random(shuffle)
    within = []
    for lv in sorted({levels[p["id"]] for p in chosen}):
        level = [q for q in chosen if levels[q["id"]] == lv]
        if key is not None:
            level.sort(key=lambda q: (key[q["id"]], q["id"]))
        if shuffle is None:
            within.extend(stratify(level, language))
        else:
            rng.shuffle(level)
            within.extend(level)
    ordered = stratify(within, {p["id"]: levels[p["id"]] for p in chosen})
    batches_ = [ordered[i:i + size] for i in range(0, need, size)]
    return batches_[::-1] if reverse else batches_


def save_plan(path: Path, batches_: list[list[dict]], note: str = "") -> None:
    """Write batches as pair IDs, so a later run can train on exactly these."""
    path.write_text(json.dumps({"note": note, "batches": [[p["id"] for p in b] for b in batches_]}, indent=0))


def load_plan(name: str | Path, pairs: list[dict], steps: int | None = None) -> list[list[dict]]:
    """A saved plan's batches (a name in rl/batch_plans/, or a path) as pairs; steps keeps the
    first that many. A pair the plan names but pairs lacks is an error, not a gap."""
    path = Path(name) if Path(name).suffix else PLANS / f"{name}.json"
    ids = json.loads(path.read_text())["batches"]
    if steps is not None:
        if steps > len(ids):
            raise ValueError(f"{path.name} has {len(ids)} batches, not {steps}")
        ids = ids[:steps]
    by_id = {p["id"]: p for p in pairs}
    missing = {i for b in ids for i in b} - by_id.keys()
    if missing:
        raise ValueError(f"{path.name} names {len(missing)} pairs that are not among the training pairs")
    return [[by_id[i] for i in b] for b in ids]


def difficulties(option_log: Path, jev_log: Path) -> dict[str, float]:
    """-log P(Jev's rounded level) under the starting judge's option probabilities."""
    outcome = sources.outcomes(jev_log)
    probabilities = sources.distributions(option_log)
    return {i: -math.log(max(probabilities[i].get(outcome[i], 0.0), 1e-9))
            for i in probabilities if i in outcome}


def split_shares(items: list, shares: list[float]) -> list[list]:
    """items cut into consecutive parts of these shares (the last takes the rest)."""
    parts, start = [], 0
    for k, share in enumerate(shares):
        end = len(items) if k == len(shares) - 1 else start + round(share * len(items))
        parts.append(items[start:end])
        start = end
    return parts


def order(pairs: list[dict], difficulty: dict[str, float], level: dict[str, str],
          seed: int) -> list[dict]:
    """The pairs in curriculum order (pairs without a difficulty go in the middle phase)."""
    rng = random.Random(seed)
    phases = [[] for _ in PHASES]
    for lv in sorted({level[p["id"]] for p in pairs}):
        ranked = sorted((p for p in pairs if level[p["id"]] == lv and p["id"] in difficulty),
                        key=lambda p: difficulty[p["id"]])
        thirds = split_shares(ranked, [1 / 3, 1 / 3, 1 / 3])
        for k, third in enumerate(thirds):
            rng.shuffle(third)
            shares = [phase[k] for phase in PHASES]
            for phase, part in zip(phases, split_shares(third, [s / sum(shares) for s in shares])):
                phase.extend(part)
    phases[1].extend(p for p in pairs if p["id"] not in difficulty)
    for phase in phases:
        rng.shuffle(phase)
    return [p for phase in phases for p in phase]


def sorted_order(pairs: list[dict], difficulty: dict[str, float], seed: int) -> list[dict]:
    """The pairs from least to most surprising to the starting judge."""
    shuffled = list(pairs)
    random.Random(seed).shuffle(shuffled)
    return sorted(shuffled, key=lambda p: difficulty.get(p["id"], math.inf))


if __name__ == "__main__":
    found = difficulties(Path(sys.argv[1]), Path(sys.argv[2]))
    Path(sys.argv[3]).write_text(json.dumps(found))
    print(f"difficulty of {len(found)} pairs, median {sorted(found.values())[len(found) // 2]:.3f}")
