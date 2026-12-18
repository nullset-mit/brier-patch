"""Record per-pair features of a start model, for designing curricula later.

For every MFHHD pair with a Jev level (English and non-English, train and validation;
never gold), from each adapter given:

    option      the A-D option readout in each of its four cyclic orders (level probabilities)
    rationale   (--draws adapters only) DRAWS sampled rationales at temperature 1, and
                the 0-3 readout after each: the forecast, whether the closing tag was
                supplied, and the rationale's length

Each line of OUT/pair_features.jsonl is one pair and adapter. Summaries (entropy of the
mean forecast, log loss against Jev, and the spread between elicitations: the mean
squared distance of each forecast's cumulative probabilities from the pair's mean) are
computed later from these raw forecasts; summarize() is one way.

    python -m rl.pair_features --adapter sft=A --adapter warm=B --draws warm --pairs P1 P2 ...
"""
import argparse
import json
import math
import random
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from elicitation import examples, readout
from labels import sources
from model.lora import BASE, load
from model.vllm_rollouts import Server, hand_over
from elicitation.option_readout import option_rows
from rl.reasoning import draw

SEED = 2000000


@torch.no_grad()
def rationale_rows(model, tokenizer, server, pairs, draws, partial, chunk=256):
    """DRAWS rationales per pair and the readout after each. vLLM samples the next chunk
    while this one is read; each finished pair is also written to ``partial``."""
    levels = readout.level_ids(tokenizer).to(model.device)
    heads = [examples.token_ids(tokenizer, readout.prompt_text(tokenizer, p)) for p in pairs]
    found = {}
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(draw, server, tokenizer, heads[:chunk], draws, SEED)
        for start in range(0, len(pairs), chunk):
            groups = pending.result()
            if start + chunk < len(pairs):
                nxt = start + chunk
                pending = pool.submit(draw, server, tokenizer, heads[nxt:nxt + chunk], draws, SEED + nxt)
            part, part_heads = pairs[start:start + chunk], heads[start:start + chunk]
            drawn = [(i, item) for i, group in enumerate(groups) for item in group]
            probs = readout.read_after(model, [part_heads[i] + item[0] for i, item in drawn], levels)
            for (i, (_, seq, f)), p in zip(drawn, probs):
                found.setdefault(part[i]["id"], []).append(dict(p=p, forced=f, tokens=len(seq)))
            for pair in part:
                print(json.dumps(dict(id=pair["id"], rationale=found[pair["id"]])), file=partial, flush=True)
            print(f"rationales: {start + len(part)}/{len(pairs)}", flush=True)
    return found


def summarize(row: dict, level: int) -> dict:
    """Entropy, log loss and spread of one record's forecasts."""
    out = {}
    for kind in ("option", "rationale"):
        forecasts = row.get(kind)
        if not forecasts:
            continue
        p = np.array([f["p"] if isinstance(f, dict) else f for f in forecasts], float)
        mean = p.mean(0)
        cdf = np.cumsum(p, 1)[:, :-1]
        out[f"{kind}_entropy"] = float(-(mean * np.log(np.clip(mean, 1e-38, None))).sum())
        out[f"{kind}_log_loss"] = float(-math.log(max(mean[level], 1e-38)))
        out[f"{kind}_spread"] = float(((cdf - cdf.mean(0)) ** 2).sum(1).mean())
        out[f"{kind}_top_agreement"] = float(np.bincount(p.argmax(1), minlength=4).max() / len(p))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", nargs="+", required=True, type=Path)
    parser.add_argument("--levels", required=True, type=Path)
    parser.add_argument("--adapter", action="append", required=True, help="NAME=PATH")
    parser.add_argument("--draws", nargs="*", default=[], help="adapters also read after rationales")
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, help="pairs per file (a smoke run)")
    parser.add_argument("--fraction", type=float, default=1.,
                        help="a random share of each file's pairs, the same for every adapter")
    args = parser.parse_args()
    targets = sources.answer_file(args.levels)
    pairs = []
    for path in args.pairs:
        rows = [p for p in json.loads(path.read_text())["articles"] if p["id"] in targets]
        if args.fraction < 1:
            rows = sorted(random.Random(SEED).sample(rows, round(len(rows) * args.fraction)), key=lambda p: p["id"])
        pairs.extend(rows[:args.limit] if args.limit else rows)
    args.out.mkdir(parents=True, exist_ok=True)
    server = Server("http://localhost:8000")
    with (args.out / "pair_features.jsonl").open("w") as out, tempfile.TemporaryDirectory() as cache:
        for number, spec in enumerate(args.adapter):
            name, path = spec.split("=", 1)
            started = time.monotonic()
            model, tokenizer = load(args.base, args.device, start_from=Path(path))
            model.eval()
            options = option_rows(model, tokenizer, pairs)
            print(f"{name}: option readout of {len(pairs)} pairs in {time.monotonic() - started:.0f}s", flush=True)
            rationales = {}
            if name in args.draws:
                hand_over(model, server, Path(cache), number)
                with (args.out / f"rationales_{name}.partial.jsonl").open("w") as partial:
                    rationales = rationale_rows(model, tokenizer, server, pairs, args.samples, partial)
            for p in pairs:
                row = dict(id=p["id"], adapter=name, split=p["split"], language=p.get("language", "en"),
                           level=int(targets[p["id"]]), option=options[p["id"]])
                if rationales:
                    row["rationale"] = rationales[p["id"]]
                row.update(summarize(row, row["level"]))
                print(json.dumps(row), file=out)
            print(f"{name}: done in {time.monotonic() - started:.0f}s", flush=True)
            del model
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
