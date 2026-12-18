"""Compare ways to train reasoning while supervising all four level logits with RPS.

The pilot of 2026-12-20 (its study and figures: ../judge_experiments/pilot/). Each arm
continues the same LoRA (fresh AdamW) on the same next batches; the update is
rl/reasoning.py's, with RPS as the answer loss. The number in an arm name is the
reasoning share of the two gradient norms. "immediate" reads the answer after an empty
rationale (the reasoning prompt and the marker alone), not the direct A-D prompt.
No gold data is read here.

    python -m rl.pilot ARM ... --pairs PAIRS --logs LOGS --start ADAPTER --out OUT --terra TERRA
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
from rl import curriculum, prdo, reasoning

ARMS = ["immediate", "sampled"] + [
    f"{kind}{pct}" for kind in ("rps", "correct", "terra") for pct in (30, 50, 70)
]
SIGNALS = {"rps": "rps", "correct": "correct", "terra": "teacher"}


def update(model, params, optimizer, batch, heads, groups, levels, targets, terra, arm):
    """RPS after each draw; in a joint arm, the rationale's signal mixed at the arm's share.
    The pilot's log calls the answer loss "rps" and records no rationale length."""
    kind = arm.rstrip("0123456789")
    signal = SIGNALS.get(kind)
    share = int(arm[len(kind):]) / 100 if signal else 0.
    record = reasoning.update(model, params, optimizer, batch, heads, groups, levels, targets,
                              answer_rule="rps", rationale=signal, share=share, traces=terra)
    record.pop("tokens")
    return dict(rps=record.pop("loss"), **record)


@torch.no_grad()
def validate(model, tokenizer, server, heads, levels, targets, samples):
    """Score each draw separately, then average. No teacher rationale at validation."""
    keys = list(heads)
    groups = (reasoning.draw(server, tokenizer, list(heads.values()), samples, 1000000) if samples else
              [[(examples.token_ids(tokenizer, readout.MARKER), [], False)] for _ in keys])
    rows = []
    for start in range(0, len(keys), 4):
        chunk = keys[start:start+4]
        sub = groups[start:start+4]
        ids = [heads[k] + item[0] for k, g in zip(chunk, sub) for item in g]
        probs = readout.batch_logits(model, ids, levels).softmax(-1).view(len(chunk), -1, 4).tolist()
        for key, group, readings in zip(chunk, sub, probs):
            rows.extend(dict(id=key, readouts=[p], forced=[f], tokens=len(seq))
                        for (_, seq, f), p in zip(group, readings))
    return {**prdo.scores(rows, targets), "readouts": rows}


def train(args, arm, server, batches, valid, targets, teacher):
    out = args.out / arm
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    model, tokenizer = load(args.base, args.device, start_from=args.start)
    model.eval()
    levels = readout.level_ids(tokenizer).to(model.device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    terra = {k: examples.token_ids(tokenizer, reasoning + readout.CLOSE) for k, reasoning in teacher.items()}
    immediate = arm == "immediate"
    marker = examples.token_ids(tokenizer, readout.MARKER)

    def head(pair):
        return examples.token_ids(tokenizer, readout.prompt_text(tokenizer, pair))

    validation = {p["id"]: head(p) for p in valid}
    (out / "config.json").write_text(json.dumps(dict(vars(args), arm=arm), default=str))
    with tempfile.TemporaryDirectory() as cache, (out / "train_log.jsonl").open("w") as log, \
            (out / "validation.jsonl").open("w") as checks:
        for step in range(len(batches) + 1):
            if not immediate:
                # Unique adapter names across arms on the same server.
                hand_over(model, server, Path(cache), ARMS.index(arm) * 10000 + step)
            if step in (0, len(batches) // 2, len(batches)):
                result = validate(model, tokenizer, server, validation, levels, targets,
                                  0 if immediate else args.eval_draws)
                print(json.dumps(dict(step=step, **result)), file=checks, flush=True)
                result.pop("readouts")
                print(arm, step, result, flush=True)
            if step == len(batches):
                break
            batch = batches[step]
            heads = [head(p) for p in batch]
            start = time.monotonic()
            groups = ([[(marker, [], False)] for _ in batch] if immediate else
                      reasoning.draw(server, tokenizer, heads, 4, step * 8))
            record = update(model, params, optimizer, batch, heads, groups, levels, targets, terra, arm)
            print(json.dumps(dict(step=step + 1, seconds=time.monotonic() - start,
                                  ids=[p["id"] for p in batch], **record)), file=log, flush=True)
    model.save_pretrained(out / "adapter")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arms", nargs="+", choices=ARMS)
    parser.add_argument("--pairs", required=True, type=Path)
    parser.add_argument("--logs", required=True, type=Path)
    parser.add_argument("--start", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--terra", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--offset", type=int, default=100)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--eval-draws", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    targets = sources.training_levels(args.logs)
    rows = json.loads(args.pairs.read_text())["articles"]
    pairs = [p for p in rows if p["split"] == "train" and p["id"] in targets]
    valid = [p for p in rows if p["split"] == "validation" and p["id"] in targets]
    if not valid or args.eval_draws < 1 or len(args.arms) != len(set(args.arms)):
        parser.error("need validation, positive eval draws and distinct arms")
    batches = curriculum.unused_batches(pairs, args.steps, args.offset, args.seed)
    teacher = {}
    if any(arm.startswith("terra") for arm in args.arms):
        if not args.terra:
            parser.error("Terra arms require --terra")
        teacher = sources.teacher_rationales(args.terra, targets, {p["id"] for b in batches for p in b})
        if not teacher:
            parser.error("no matching Terra traces")
    server = Server("http://localhost:8000")
    for arm in args.arms:
        train(args, arm, server, batches, valid, targets, teacher)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
