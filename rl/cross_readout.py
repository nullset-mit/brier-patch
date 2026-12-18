"""Cross the rationale writer with the post-rationale reader.

Every rationale adapter given writes DRAWS rationales for each English validation pair
(the screen's validation set). Every readout adapter then reads all of them: the 0-3
readout after the rationale and the closing marker. Each (writer, reader) cell is
scored on the same pairs, and two cells with the same writer are scored on the very
same rationales, so their difference is paired.

    python -m rl.cross_readout --rationale start=A --rationale rps90=B \
        --readout start=A --readout rps90=B --valid-pairs P --levels L --out OUT

OUT/readouts.jsonl has one line per pair, draw, writer and reader (the forecast, whether
the marker was supplied, the rationale's length); OUT/rationales.jsonl the rationales
themselves; OUT/summary.json each cell's scores (prdo.scores).
"""
import argparse
import json
import tempfile
import time
from pathlib import Path

import torch

from elicitation import examples, readout
from labels import sources
from model.lora import BASE, load
from model.vllm_rollouts import Server, hand_over
from rl import prdo
from rl.reasoning import draw

SEED = 3000000


def named(specs):
    return [tuple(s.split("=", 1)) for s in specs]


@torch.no_grad()
def write(model, tokenizer, server, pairs, heads, draws, number, cache):
    """DRAWS rationales per pair from the model the server is handed."""
    hand_over(model, server, cache, number)
    found = {}
    for start in range(0, len(pairs), 64):
        part = pairs[start:start + 64]
        groups = draw(server, tokenizer, [heads[p["id"]] for p in part], draws, SEED + start)
        for pair, group in zip(part, groups):
            found[pair["id"]] = [dict(answer=a, tokens=len(seq), forced=f) for a, seq, f in group]
    return found


def read(model, tokenizer, heads, rationales):
    """The 0-3 readout after each rationale."""
    levels = readout.level_ids(tokenizer).to(model.device)
    jobs = [(key, d) for key, rs in rationales.items() for d in range(len(rs))]
    probs = readout.read_after(model, [heads[key] + rationales[key][d]["answer"] for key, d in jobs], levels)
    return dict(zip(jobs, probs))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rationale", action="append", required=True, help="NAME=ADAPTER, a writer")
    parser.add_argument("--readout", action="append", required=True, help="NAME=ADAPTER, a reader")
    parser.add_argument("--valid-pairs", required=True, type=Path)
    parser.add_argument("--levels", required=True, type=Path)
    parser.add_argument("--draws", type=int, default=8)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, help="pairs (a smoke run)")
    args = parser.parse_args()
    targets = sources.answer_file(args.levels)
    pairs = sources.split_pairs(args.valid_pairs, "validation", targets)[:args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    server = Server("http://localhost:8000")
    writers, readers = named(args.rationale), named(args.readout)
    written, heads = {}, None
    with tempfile.TemporaryDirectory() as cache:
        for number, (name, path) in enumerate(writers):
            started = time.monotonic()
            model, tokenizer = load(args.base, args.device, start_from=Path(path))
            model.eval()
            if heads is None:
                heads = {p["id"]: examples.token_ids(tokenizer, readout.prompt_text(tokenizer, p)) for p in pairs}
            written[name] = write(model, tokenizer, server, pairs, heads, args.draws, number, Path(cache))
            print(f"writer {name}: {len(pairs)} x {args.draws} in {time.monotonic() - started:.0f}s", flush=True)
            del model
            torch.cuda.empty_cache()
    with (args.out / "rationales.jsonl").open("w") as out:
        for name, found in written.items():
            for key, rs in found.items():
                for d, r in enumerate(rs):
                    print(json.dumps(dict(writer=name, id=key, draw=d, tokens=r["tokens"], forced=r["forced"],
                                          text=tokenizer.decode(r["answer"]))), file=out)
    summary = {}
    with (args.out / "readouts.jsonl").open("w") as out:
        for name, path in readers:
            started = time.monotonic()
            model, tokenizer = load(args.base, args.device, start_from=Path(path))
            model.eval()
            for writer, found in written.items():
                probs = read(model, tokenizer, heads, found)
                rows = []
                for key, rs in found.items():
                    for d, r in enumerate(rs):
                        row = dict(writer=writer, reader=name, id=key, draw=d, level=int(targets[key]),
                                   p=probs[key, d], forced=r["forced"], tokens=r["tokens"])
                        print(json.dumps(row), file=out)
                        rows.append(dict(id=key, readouts=[row["p"]], forced=[r["forced"]]))
                summary[f"{writer}>{name}"] = prdo.scores(rows, targets)
                print(writer, ">", name, json.dumps(summary[f"{writer}>{name}"]), flush=True)
            print(f"reader {name}: done in {time.monotonic() - started:.0f}s", flush=True)
            del model
            torch.cuda.empty_cache()
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
