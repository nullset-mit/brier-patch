"""Train the four level probabilities after a sampled rationale (PRDO).

    python -m rl.prdo --pairs PAIRS --logs LOGS --base START --out OUT [--rule log|brier|rps|thermometer_log]
    python -m rl.prdo --evaluate NAME --base START [--adapter DIR] --out EVAL_DIR

1. Sample reasoning until </reasoning> or a length limit. Supply the answer marker.
2. Replay that prefix in PyTorch. Score the next-token logits for 0..3 against
   one observed level. Average losses across rationales, without sampling an answer.
3. Optionally reinforce the rationale tokens too (RLCD stage 2, --score-function).
   Their reward is minus the readout loss with a leave-one-out baseline and
   optional log-ratio penalty (--kl-beta). --anchor separately adds exact token KL.

Validation takes one rationale per pair. Evaluation saves all the gold-pair
readouts to EVAL_DIR/NAME/post_rationale.json for analysis.
"""

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import torch

from elicitation import examples, readout
from labels import sources
from model.lora import BASE, load
from model.vllm_rollouts import Server, hand_over, post
from rl import curriculum
from rl.reasoning import leave_one_out  # noqa: F401  (shared with the screen; tests use prdo.leave_one_out)
from scoring import losses


class Sampler:
    """Rationales from the vLLM server (holding the start model, handed the adapter)
    or, without one, from the trainer's own model (the tests)."""

    def __init__(self, model, tokenizer, server: Server | None):
        self.model, self.tokenizer, self.server = model, tokenizer, server

    def sample(self, texts: list[str], n: int, temperature: float, max_new: int) -> list[list[str]]:
        if self.server is not None:
            return self._served(texts, n, temperature, max_new)
        return [self._local(text, n, temperature, max_new) for text in texts]

    def _served(self, texts, n, temperature, max_new):
        from concurrent.futures import ThreadPoolExecutor

        def one(text: str) -> list[str]:
            reply = post(f"{self.server.url}/v1/completions", {
                "model": self.server.adapter, "prompt": examples.token_ids(self.tokenizer, text),
                "n": n, "temperature": temperature, "min_p": 0.0, "repetition_penalty": 1.0,
                "top_p": 1.0, "top_k": -1, "max_tokens": max_new, "stop": [readout.CLOSE],
                "include_stop_str_in_output": True, "skip_special_tokens": False})
            return [c["text"] for c in reply["choices"]]
        with ThreadPoolExecutor(max_workers=max(1, len(texts))) as pool:
            return list(pool.map(one, texts))

    @torch.no_grad()
    def _local(self, text, n, temperature, max_new):
        ids = torch.tensor([examples.token_ids(self.tokenizer, text)], device=self.model.device)
        out = self.model.generate(ids, do_sample=True, temperature=temperature, top_p=1.0,
                                  top_k=0, repetition_penalty=1.0,
                                  max_new_tokens=max_new, num_return_sequences=n,
                                  pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id)
        replies = []
        for row in out[:, ids.shape[1]:].tolist():
            if self.tokenizer.eos_token_id in row:
                row = row[:row.index(self.tokenizer.eos_token_id)]
            replies.append(self.tokenizer.decode(row, skip_special_tokens=False))
        return replies


def read_pairs(sampler: Sampler, model, tokenizer, pairs: list[dict], n: int, max_new: int,
               temperature: float = 1.0, form: str = "rlvr") -> list[dict]:
    """n rationales of each pair and their readouts (no gradient)."""
    levels = readout.level_ids(tokenizer)
    texts = [readout.prompt_text(tokenizer, p, form) for p in pairs]
    sampled = sampler.sample(texts, n, temperature, max_new)
    rows = []
    with torch.no_grad():
        for pair, text, replies in zip(pairs, texts, sampled, strict=True):
            reads, forced, lengths = [], [], []
            for reply in replies:
                rationale, was_forced = readout.rationale_of(reply)
                ids, start = readout.inputs(tokenizer, text, rationale)
                options, _ = readout.logits(model, ids, levels)
                reads.append(options.softmax(-1).tolist())
                forced.append(was_forced)
                lengths.append(readout.rationale_end(tokenizer, text, rationale, ids) - start)
            rows.append({"id": pair["id"], "readouts": reads, "forced": forced, "tokens": lengths})
    return rows


def rationale_logp(logits: torch.Tensor, ids: list[int], start: int, end: int) -> torch.Tensor:
    """The summed log-probability of the rationale's tokens, ids[start:end], under the
    model whose logits these are."""
    if start >= end:
        return logits.new_zeros(())
    targets = torch.tensor(ids[start:end], device=logits.device)
    return torch.log_softmax(logits[start - 1:end - 1].float(), -1).gather(1, targets[:, None]).sum()


@torch.no_grad()
def rationale_advantages(model, inputs: list, levels: torch.Tensor, y: int,
                         args) -> tuple[list[float], list[float]]:
    """RLCD stage 2 (openjev-rlcd's single_surrogate): each rationale's reward is the proper
    score of its own readout, R_i = -loss(u_i, y), shaped by the KL penalty
    -kl_beta * log(pi / pi_start)(r_i) when kl_beta > 0, with a leave-one-out
    baseline. Read without gradient (the model is in eval mode, so the readouts equal the
    ones trained on). Returns the advantages and the log-ratios."""
    local, ratios = [], []
    for (ids, start, end), _ in inputs:
        options, logits = readout.logits(model, ids, levels)
        reward = -losses.option_loss(options, y, args.rule).item()
        if args.kl_beta > 0:
            with model.disable_adapter():
                reference = model(input_ids=torch.tensor([ids], device=model.device)).logits[0]
            ratio = (rationale_logp(logits, ids, start, end)
                     - rationale_logp(reference, ids, start, end)).item()
            ratios.append(ratio)
            reward -= args.kl_beta * ratio
        local.append(reward)
    return leave_one_out(local), ratios


def scores(rows: list[dict], outcome: dict) -> dict:
    """Score the first readout of each pair, including both ordinal losses."""
    hits, briers, ranks, logs, threshold_logs, forced = [], [], [], [], [], []
    for row in rows:
        y = int(outcome[row["id"]])
        u = row["readouts"][0]
        hits.append(float(max(range(4), key=u.__getitem__) == y))
        briers.append(sum((p - (k == y)) ** 2 for k, p in enumerate(u)))
        p, target = torch.tensor(u), torch.eye(len(u))[y]
        ranks.append(losses.rps(p, target).item())
        threshold_logs.append(losses.thermometer_log(p.clamp_min(1e-38).log(), target).item())
        logs.append(-math.log(max(u[y], 1e-38)))
        forced.append(float(row["forced"][0]))
    n = max(len(rows), 1)
    return {"accuracy": sum(hits) / n, "brier": sum(briers) / n, "log_loss": sum(logs) / n,
            "rps": sum(ranks) / n, "thermometer_log": sum(threshold_logs) / n,
            "forced_marker": sum(forced) / n}


def rationale_kl(model, logits, ids, start, end):
    """Exact KL(policy || start model) over just the rationale, excluding the marker."""
    span = slice(start - 1, end - 1)
    with torch.no_grad(), model.disable_adapter():
        reference = model(input_ids=torch.tensor([ids], device=model.device)).logits[0, span]
    policy = logits[span].float().log_softmax(-1)
    return (policy.exp() * (policy - reference.float().log_softmax(-1))).sum()


def train(args) -> None:
    torch.manual_seed(args.seed)
    outcome = sources.training_levels(args.logs)
    rows = json.loads(args.pairs.read_text())["articles"]
    usable = [p for p in rows if p["id"] in outcome]
    pairs = [p for p in usable if p["split"] == "train"]
    held_out = [p for p in usable if p["split"] == "validation"]
    if not pairs:
        raise ValueError("no eligible training pairs, check the label logs")
    args.out.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load(args.base, args.device)
    model.eval()   # no dropout: the readout is the deployed model's
    server = Server(args.server) if args.rollouts == "vllm" else None
    if server is not None:
        hand_over(model, server, args.out, 0)
    sampler = Sampler(model, tokenizer, server)
    levels = readout.level_ids(tokenizer)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    plan = list(curriculum.batches(pairs, args.pairs_per_step, args.seed, args.steps,
                                   stratify_by=outcome if args.stratify else None))
    keep = {int(x) for x in args.checkpoints.split(",") if x} | {len(plan)}
    log = (args.out / "train_log.jsonl").open("w")
    validation_log = (args.out / "validation.jsonl").open("w")
    print(json.dumps({**{k: str(v) for k, v in vars(args).items()}, "train_pairs": len(pairs),
                      "validation_pairs": len(held_out), "steps": len(plan)}), flush=True)

    def checkpoint(step: int) -> None:
        model.save_pretrained(args.out / "checkpoints" / f"step{step}")
        if held_out:
            read = read_pairs(sampler, model, tokenizer, held_out, 1, args.max_new)
            record = {"step": step, **scores(read, outcome)}
            print(json.dumps({"validation": record}), flush=True)
            validation_log.write(json.dumps({**record, "readouts": read}) + "\n")
            validation_log.flush()

    if 0 in keep:
        checkpoint(0)
    for step, chosen in enumerate(plan, 1):
        started = time.time()
        texts = [readout.prompt_text(tokenizer, p) for p in chosen]
        sampled = sampler.sample(texts, args.rationales, args.temperature, args.max_new)
        sampled_at = time.time()
        count = sum(len(r) for r in sampled)
        readout_losses, hits, forced, lengths = [], [], [], []
        dispersion, kls, ratios = [], [], []
        for pair, text, replies in zip(chosen, texts, sampled, strict=True):
            y = int(outcome[pair["id"]])
            inputs = []
            for rationale, was_forced in map(readout.rationale_of, replies):
                ids, start = readout.inputs(tokenizer, text, rationale)
                inputs.append(((ids, start, readout.rationale_end(tokenizer, text, rationale, ids)), was_forced))
            if args.score_function > 0:
                advantages, kl_terms = rationale_advantages(model, inputs, levels, y, args)
                ratios += kl_terms
            reads = []
            for i, ((ids, start, end), was_forced) in enumerate(inputs):
                options, logits = readout.logits(model, ids, levels)
                loss = losses.option_loss(options, y, args.rule)
                readout_losses.append(loss.item())
                if args.score_function > 0:   # RLCD stage 2: REINFORCE on the rationale's tokens
                    logp = rationale_logp(logits, ids, start, end)
                    loss = loss - args.score_function * advantages[i] * logp
                if args.anchor > 0:
                    kl = rationale_kl(model, logits, ids, start, end)
                    kls.append(kl.item())
                    loss = loss + args.anchor * kl
                (loss / count).backward()
                u = options.detach().softmax(-1)
                hits.append(float(int(u.argmax()) == y))
                forced.append(float(was_forced))
                lengths.append(end - start)
                reads.append(u)
            dispersion.append(torch.stack(reads).var(dim=0, correction=0).sum().item())
        torch.nn.utils.clip_grad_norm_(params, args.clip)
        optimizer.step()
        optimizer.zero_grad()
        record = {"step": step, "levels": curriculum.level_counts(chosen, outcome),
                  "loss": sum(readout_losses) / count, "accuracy": sum(hits) / len(hits),
                  "forced_marker": sum(forced) / len(forced), "rationale_tokens": sum(lengths) / len(lengths),
                  "dispersion": sum(dispersion) / len(dispersion),
                  "rationale_log_ratio": sum(ratios) / len(ratios) if ratios else None,
                  "anchor_kl": sum(kls) / len(kls) if kls else None,
                  "seconds": {"sample": round(sampled_at - started, 1),
                              "train": round(time.time() - sampled_at, 1)}}
        print(json.dumps(record), flush=True)
        log.write(json.dumps(record) + "\n")
        log.flush()
        if server is not None:
            hand_over(model, server, args.out, step)  # validate and sample with the same weights
        if step in keep:
            checkpoint(step)
    model.save_pretrained(args.out / "adapter")


def gold_pairs(limit: int | None) -> tuple[list[dict], dict]:
    """HedBench's 1,000 gold pairs as pairs, and their gold levels."""
    from hedbench.headline_accuracy import gold_dataset
    samples = list(gold_dataset(limit))
    pairs = [{"id": str(s.id), "article": s.metadata["article"], "headline": s.metadata["headline"]}
             for s in samples]
    return pairs, {str(s.id): s.target for s in samples}


def evaluate(args) -> None:
    torch.manual_seed(args.seed)
    model, tokenizer = load(args.base, args.device, start_from=args.adapter)
    model.eval()
    server = Server(args.server) if args.rollouts == "vllm" else None
    out = args.out / args.evaluate
    out.mkdir(parents=True, exist_ok=True)
    if server is not None:
        hand_over(model, server, out, 0)   # the adapter (or a zero one) to sample with
    sampler = Sampler(model, tokenizer, server)
    pairs, gold = gold_pairs(args.limit)
    rows = []
    for start in range(0, len(pairs), 64):
        rows += read_pairs(sampler, model, tokenizer, pairs[start:start + 64], args.eval_rationales,
                           args.max_new, form=args.format)
    for row in rows:
        row["gold"] = gold[row["id"]]
    (out / "post_rationale.json").write_text(json.dumps(rows))
    shutil.rmtree(out / "rollout_adapters", ignore_errors=True)   # only the server needed it
    print(json.dumps({"evaluated": args.evaluate, "pairs": len(rows),
                      **scores(rows, {r["id"]: r["gold"] for r in rows})}), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pairs", type=Path)
    parser.add_argument("--logs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--rule", choices=losses.READOUT_RULES, default="log")
    parser.add_argument("--anchor", type=float, default=0.0, help="token-anchor weight (paper: 0.01)")
    parser.add_argument("--score-function", type=float, default=0.0,
                        help="RLCD stage 2 (openjev-rlcd --sf-coef; its paper: 0.3): REINFORCE on the rationales, "
                             "each rewarded by its own readout's proper score; 0 = PRDO alone")
    parser.add_argument("--kl-beta", type=float, default=0.0,
                        help="with --score-function: KL to the start model as reward shaping (openjev-rlcd: 0.04)")
    parser.add_argument("--stratify", action="store_true",
                        help="spread levels evenly through each pass, preserving their frequencies")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--pairs-per-step", type=int, default=8)
    parser.add_argument("--rationales", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-new", type=int, default=400, help="rationale tokens before the marker is forced")
    parser.add_argument("--checkpoints", default="0,50,100,200,300")
    parser.add_argument("--rollouts", choices=["hf", "vllm"], default="hf")
    parser.add_argument("--server", default="http://localhost:8000")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--evaluate", metavar="NAME", help="read the gold pairs out instead of training")
    parser.add_argument("--adapter", type=Path, help="--evaluate: the adapter to read with (none: the start)")
    parser.add_argument("--eval-rationales", type=int, default=4)
    parser.add_argument("--limit", type=int, help="--evaluate: gold pairs (a smoke run)")
    parser.add_argument("--format", choices=["rlvr", "argue"], default="rlvr",
                        help="--evaluate: the rationale's prompt (argue: a case for each level, then decide)")
    args = parser.parse_args()
    if args.max_new < 1 or args.eval_rationales < 1:
        parser.error("max-new and eval-rationales must be positive")
    if args.evaluate:
        evaluate(args)
    else:
        if not (args.pairs and args.logs):
            parser.error("training needs --pairs and --logs")
        if args.rationales < 1 or args.temperature <= 0 or args.pairs_per_step < 1 or args.steps < 0:
            parser.error("need positive rationales, temperature and pairs-per-step, and nonnegative steps")
        if args.score_function < 0 or args.anchor < 0 or args.kl_beta < 0:
            parser.error("score-function, anchor and kl-beta must be nonnegative")
        if args.score_function and (args.rationales < 2 or args.temperature != 1):
            parser.error("rationale reinforcement requires at least two rationales and temperature 1")
        train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
