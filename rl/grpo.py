"""GRPO-style RL of Qwen3.5-2B (LoRA) as a headline-accuracy judge, for one method:

  rlvr     answer only, reward 1[correct] (the control)
  rlcr     answer and confidence in one rollout, 1[correct] - Brier
  doubt    Rewarding Doubt: confidence in a frozen answer (the untrained model's
           stated-confidence answer), clipped log score
  verbal   multi-answer RLCR on the full verbalized distribution, 1 - Brier/K

    python -m rl.grpo METHOD --pairs PAIRS --logs LOGS --out OUT [--steps 200]

Each step takes the next --prompts pairs of a shuffled pass over the training
pairs (each pair once per pass; --steps 0 is one full pass) and samples --group
rollouts of each. Advantages are reward minus the group mean (Dr. GRPO, no
division by the spread); groups whose rewards are all equal are dropped (DAPO's
dynamic sampling, without refilling). The batch is used for --passes optimizer
steps over disjoint parts (default 1: every update is on-policy), with
token-level normalisation and either DAPO's clip-higher PPO loss or CISPO's.
Outcomes are Jev's rounded levels.

Log-probabilities are those of the policy that sampled: logits divided by the
method's sampling temperature, dropout off (the model stays in eval mode; its
gradients still flow), and the KL reference at the same temperature.

Every step logs rewards, validity per attempt, calibration on valid replies and
what kind of signal the groups carried (diagnostics.py). Checkpoints are kept
under their own names at --checkpoints steps (and the last as adapter/); with
vLLM rollouts each is also scored on the validation pairs, one greedy reply each
(validation.jsonl).

--base may be a merged model (such as option_b2 merged into Qwen3.5-2B); a new
LoRA adapter is trained on it, so --kl penalises (k3 estimator, per token) the
policy's divergence from that start, which is the model with the adapter off.
--rollouts vllm samples from a vLLM server holding --base (vllm_rollouts.py),
handed the adapter after every step; if it cannot load LoRA weights on the
linear-attention layers, the adapter leaves them out (said in the log).
"""

import argparse
import json
import time
from pathlib import Path

import torch

from elicitation import examples, formats
from labels import sources
from model.lora import BASE, TARGETS_NO_LINEAR_ATTENTION, load
from model.vllm_rollouts import Server, hand_over
from rl import curriculum, diagnostics, rewards

MAX_NEW = {"rlcr": 700, "rlvr": 500, "doubt": 120, "verbal": 160}
TEMPERATURE = {"rlcr": 0.7, "rlvr": 0.7, "doubt": 1.0, "verbal": 1.0}
CLIP_LOW, CLIP_HIGH = 0.2, 0.28


def prompt_ids(tokenizer, turns: formats.Turns) -> list[int]:
    """The conversation, ready for the reply, with the reply's prefill already written."""
    return examples.token_ids(tokenizer, examples.chat_text(tokenizer, turns.turns) + turns.prefill)


def reply_text(tokenizer, reply: list[int], prefill: str) -> str:
    """The reply as the parsers see it: the prefill, then the generated text, keeping
    tags that are special tokens but not the end-of-turn tokens."""
    end = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")}
    kept = [t for t in reply if t not in end]
    return prefill + tokenizer.decode(kept, skip_special_tokens=False)


@torch.no_grad()
def rollouts(model, tokenizer, ids: list[int], group: int, method: str) -> tuple[list, list]:
    """group sampled replies to one prompt: their token ids, and whether each was cut off."""
    prompt = torch.tensor([ids], device=next(model.parameters()).device)
    out = model.generate(prompt, do_sample=True, temperature=TEMPERATURE[method], top_p=1.0,
                         top_k=0, repetition_penalty=1.0,
                         max_new_tokens=MAX_NEW[method], num_return_sequences=group,
                         pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
    replies, truncated = [], []
    for row in out[:, len(ids):].tolist():
        if tokenizer.eos_token_id in row:
            row = row[: row.index(tokenizer.eos_token_id) + 1]
            truncated.append(False)
        else:
            truncated.append(True)
        replies.append(row)
    return replies, truncated


def token_logprobs(model, ids: list[int], reply: list[int], temperature: float = 1.0) -> torch.Tensor:
    """The log-probability of each reply token given everything before it, under
    sampling at this temperature."""
    sequence = torch.tensor([ids + reply], device=next(model.parameters()).device)
    logits = model(input_ids=sequence).logits[0, len(ids) - 1: -1].float() / temperature
    return torch.log_softmax(logits, -1).gather(1, sequence[0, len(ids):, None])[:, 0]


def policy_loss(new: torch.Tensor, old: torch.Tensor, advantage: float, kind: str) -> torch.Tensor:
    """Summed token loss (normalised by the caller by the batch's token count)."""
    ratio = torch.exp(new - old)
    if kind == "cispo":
        weight = torch.clamp(ratio, max=1 + CLIP_HIGH).detach()
        return -(weight * advantage * new).sum()
    clipped = torch.clamp(ratio, 1 - CLIP_LOW, 1 + CLIP_HIGH)
    return -torch.minimum(ratio * advantage, clipped * advantage).sum()


def k3(new: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Each token's k3 estimate of KL(policy || reference): exp(r) - r - 1, r = ref - new."""
    r = reference - new
    return torch.exp(r) - r - 1


def frozen_answers(log: Path) -> dict[str, tuple[str, str]]:
    """Rewarding Doubt's frozen answers: the start model's stated-confidence first
    turn (its raw reply, and the level it gave), from this log directory."""
    replies = sources.replies(log, "answer_reply")
    levels = sources.answered_levels(log)
    return {i: (replies[i][0], levels[i]) for i in replies if i in levels}


def validate(server: Server, tokenizer, pairs: list[dict], args, frozen: dict,
             outcome: dict) -> dict:
    """One greedy reply per validation pair from the adapter the server holds."""
    turns_of = [formats.conversation(args.method, p, frozen[p["id"]][0] if p["id"] in frozen
                                     else None, args.bins) for p in pairs]
    sampled = server.sample_many([prompt_ids(tokenizer, t) for t in turns_of], 1, 0.0,
                                 MAX_NEW[args.method], END_IDS(tokenizer))
    scored = []
    for pair, turns, (replies, truncated, _) in zip(pairs, turns_of, sampled, strict=True):
        answer = frozen.get(pair["id"])
        scored.append(rewards.score(args.method, reply_text(tokenizer, replies[0], turns.prefill),
                                    outcome[pair["id"]],
                                    answer[1] == outcome[pair["id"]] if answer else None,
                                    truncated[0], args.bins, args.reward_rule))
    stats = diagnostics.reply_stats(scored)
    # Each reply's reading too, so log loss and calibration curves can be drawn later.
    stats["replies"] = [{"id": p["id"], "correct": read.get("correct"),
                         "confidence": read.get("confidence"), "truncated": read.get("truncated")}
                        for p, (_, read) in zip(pairs, scored, strict=True)]
    return stats


def END_IDS(tokenizer) -> list[int]:  # noqa: N802  (a fixed list per tokenizer)
    """The ids that end a reply: the chat turn's end first (what is appended when a
    server leaves the stop token out), then the tokenizer's end of text."""
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    ids = [im_end] if isinstance(im_end, int) and im_end != tokenizer.unk_token_id else []
    return ids + [tokenizer.eos_token_id]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("method", choices=["rlvr", "rlcr", "doubt", "verbal"])
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stratify", action="store_true",
                        help="spread levels evenly through each pass, preserving their frequencies")
    parser.add_argument("--steps", type=int, default=0, help="batches (0: one pass over the pairs)")
    parser.add_argument("--prompts", type=int, default=4)
    parser.add_argument("--group", type=int, default=8)
    parser.add_argument("--passes", type=int, default=1,
                        help="optimizer steps per batch, over disjoint parts (1: on-policy)")
    parser.add_argument("--loss", choices=["dapo", "cispo"], default="dapo")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--kl", type=float, default=0.0, help="weight of the KL to the start")
    parser.add_argument("--rollouts", choices=["hf", "vllm"], default="hf")
    parser.add_argument("--server", default="http://localhost:8000")
    parser.add_argument("--frozen", default="base_stated",
                        help="Rewarding Doubt: the log directory (in --logs) of the frozen answers")
    parser.add_argument("--bins", type=int, help="Rewarding Doubt: ask for a bin midpoint")
    parser.add_argument("--reward-rule", choices=["brier", "log"], default="brier",
                        help="RLCR's scoring rule for the confidence (rewards.rlcr)")
    parser.add_argument("--curriculum", type=Path,
                        help="a JSON of each pair's difficulty (curriculum.py): one pass, easy to hard")
    parser.add_argument("--curriculum-order", choices=["phased", "sorted"], default="phased",
                        help="phased: curriculum.order's three phases; sorted: strictly by difficulty")
    parser.add_argument("--checkpoints", default="0,10,25,50,100,150,300,450",
                        help="steps whose adapter is kept (and validated); the last always is")
    args = parser.parse_args()

    if args.group < 2 or args.passes < 1 or args.prompts < 1 or args.steps < 0:
        parser.error("need group >= 2, passes and prompts >= 1, steps >= 0")
    torch.manual_seed(args.seed)
    outcome = sources.training_levels(args.logs)
    frozen = frozen_answers(args.logs / args.frozen) if args.method == "doubt" else {}
    rows = json.loads(args.pairs.read_text())["articles"]
    usable = [p for p in rows if p["id"] in outcome and (args.method != "doubt" or p["id"] in frozen)]
    pairs = [p for p in usable if p["split"] == "train"]
    held_out = [p for p in usable if p["split"] == "validation"]
    if not pairs:
        parser.error("no eligible training pairs, check the label and frozen answer logs")
    args.out.mkdir(parents=True, exist_ok=True)
    server = Server(args.server) if args.rollouts == "vllm" else None
    model, tokenizer = load(args.base, args.device)
    if server is not None:
        try:
            hand_over(model, server, args.out, 0)
        except RuntimeError as error:
            if " 401 " in str(error) or " 403 " in str(error):
                raise  # the server refused us, not the adapter
            # Otherwise retried once without the linear-attention layers; a server that
            # is down fails that retry too.
            print(json.dumps({"lora_without_linear_attention": str(error)[:300]}), flush=True)
            model, tokenizer = load(args.base, args.device, targets=TARGETS_NO_LINEAR_ATTENTION)
            hand_over(model, server, args.out, 0)
    model.eval()   # no dropout: the scored log-probabilities are the sampling policy's
    end_ids = END_IDS(tokenizer)
    temperature = TEMPERATURE[args.method]
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    if args.curriculum:
        difficulty = json.loads(args.curriculum.read_text())
        ordered = (curriculum.sorted_order(pairs, difficulty, args.seed) if args.curriculum_order == "sorted"
                   else curriculum.order(pairs, difficulty, outcome, args.seed))
        if args.stratify:
            ordered = curriculum.stratify(ordered, outcome)
        plan = [ordered[i: i + args.prompts] for i in range(0, len(ordered), args.prompts)]
        plan = plan[: args.steps] if args.steps else plan   # --steps cuts the pass short
    else:
        plan = list(curriculum.batches(pairs, args.prompts, args.seed, args.steps,
                                       stratify_by=outcome if args.stratify else None))
    keep = {int(x) for x in args.checkpoints.split(",") if x} | {len(plan)}
    log = (args.out / "train_log.jsonl").open("w")
    validation_log = (args.out / "validation.jsonl").open("w")
    print(json.dumps({**{k: str(v) for k, v in vars(args).items()}, "eligible_pairs": len(pairs),
                      "validation_pairs": len(held_out), "steps": len(plan),
                      "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)}),
          flush=True)

    def checkpoint(step: int) -> None:
        model.save_pretrained(args.out / "checkpoints" / f"step{step}")
        if server is not None and held_out:
            record = {"step": step, **validate(server, tokenizer, held_out, args, frozen, outcome)}
            print(json.dumps({"validation": {k: v for k, v in record.items() if k != "replies"}}),
                  flush=True)
            validation_log.write(json.dumps(record) + "\n")
            validation_log.flush()

    if 0 in keep:
        checkpoint(0)
    for step, chosen in enumerate(plan, 1):
        started = time.time()
        batch, scored_all, lengths, kinds, spreads = [], [], [], [], []
        turns_of = [formats.conversation(args.method, pair, frozen[pair["id"]][0]
                                         if pair["id"] in frozen else None, args.bins)
                    for pair in chosen]
        prompts_ = [prompt_ids(tokenizer, turns) for turns in turns_of]
        if server is not None:
            sampled = server.sample_many(prompts_, args.group, temperature,
                                         MAX_NEW[args.method], end_ids)
        else:
            sampled = [(*rollouts(model, tokenizer, ids, args.group, args.method), [])
                       for ids in prompts_]
        kept = []
        replay_gap = None
        for pair, turns, ids, (replies, truncated, served) in zip(chosen, turns_of, prompts_,
                                                                  sampled, strict=True):
            answer = frozen.get(pair["id"])
            scored = [rewards.score(args.method, reply_text(tokenizer, r, turns.prefill),
                                    outcome[pair["id"]],
                                    answer[1] == outcome[pair["id"]] if answer else None, t,
                                    args.bins, args.reward_rule)
                      for r, t in zip(replies, truncated, strict=True)]
            scored_all += scored
            lengths += [len(r) for r in replies]
            kinds.append(diagnostics.group_kind(scored))
            totals = [r.total for r, _ in scored]
            mean = sum(totals) / len(totals)
            if kinds[-1] == "constant":
                continue  # every rollout scored the same: no signal (dynamic sampling)
            kept.append(pair)
            spreads += [abs(t - mean) for t in totals]
            with torch.no_grad():
                old = [token_logprobs(model, ids, r, temperature) for r in replies]
                if replay_gap is None and served and len(served[0]) == len(replies[0]):
                    # The server's log-probabilities against the trainer's for the same
                    # tokens, at the sampling temperature and at 1 (which one the server
                    # reports depends on its settings): one should be near 0.
                    reported = torch.tensor(served[0], device=old[0].device)
                    replay_gap = {
                        "at_temperature": (old[0] - reported).abs().mean().item(),
                        "at_1": (token_logprobs(model, ids, replies[0]) - reported).abs().mean().item()}
                reference = [None] * len(replies)
                if args.kl > 0:
                    with model.disable_adapter():
                        reference = [token_logprobs(model, ids, r, temperature) for r in replies]
            batch += [(ids, r, o, t - mean, ref) for r, o, t, ref
                      in zip(replies, old, totals, reference, strict=True)]
        kl_sum, kl_tokens = 0.0, 0
        for part_index in range(args.passes):
            part = batch[part_index::args.passes]
            tokens = sum(len(r) for _, r, _, _, _ in part)
            for ids, reply, old, advantage, reference in part:
                new = token_logprobs(model, ids, reply, temperature)
                loss = policy_loss(new, old, advantage, args.loss)
                if reference is not None:
                    divergence = k3(new, reference)
                    kl_sum += divergence.sum().item()
                    kl_tokens += len(reply)
                    loss = loss + args.kl * divergence.sum()
                (loss / max(tokens, 1)).backward()
            if part:
                optimizer.step()
                optimizer.zero_grad()
        record = {"step": step, "levels": curriculum.level_counts(chosen, outcome),
                  "attempted_groups": len(chosen),
                  "kept_groups": len(kept), "kept_levels": curriculum.level_counts(kept, outcome),
                  "empty_update": not batch,
                  "seconds": round(time.time() - started, 1),
                  "kl_to_start": kl_sum / kl_tokens if kl_tokens else None,
                  "replay_gap": replay_gap,
                  "mean_length": sum(lengths) / len(lengths),
                  **diagnostics.reply_stats(scored_all), **diagnostics.group_stats(kinds, spreads)}
        print(json.dumps(record), flush=True)
        log.write(json.dumps(record) + "\n")
        log.flush()
        if server is not None:
            hand_over(model, server, args.out, step)  # validation and the next batch both use this update
        if step in keep:
            checkpoint(step)
    model.save_pretrained(args.out / "adapter")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
