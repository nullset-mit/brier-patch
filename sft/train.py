"""Train one LoRA adapter on Qwen3.5-2B or a merged Qwen checkpoint.

    python -m sft.train option_b2l --pairs labels/data/mfhhd_train.json --levels levels.json --out OUT
    python -m sft.train text_terra --pairs labels/data/mfhhd_train.json --logs LOGS --out OUT

--levels maps pair IDs to one observed level each: the option and P(True) variants need
nothing else. LOGS holds levels.json (pair ID to level) or historical Jev logs and any
model replies the other variants need. Option and P(True) prompts use a fresh
random order every epoch. Anchored variants (anchor.py)
add a KL penalty towards the corrected untrained model. conftuner_k trains in
two phases, a text-SFT warm start and then ConfTuner, one epoch each. The
adapter with the lowest validation loss (of the last phase) is kept, counting
the phase's start (epoch 0): one that training only made worse is not kept.
A variant in builders.WARM_STARTS starts from that variant's adapter, found beside
OUT, instead of a new one.
"""

import argparse
import json
import random
import shutil
from pathlib import Path

import torch

from elicitation import examples
from labels import sources
from model.lora import BASE, load
from scoring import losses
from sft import anchor as anchoring
from sft import builders
from sft import tuning as tuning_


def target_loss(logits: torch.Tensor, example: dict,
                digit_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The example's own loss (see losses.py), and its code probabilities if it has codes."""
    device = logits.device
    if example["kind"] == "text":
        labels_ = torch.tensor(example["labels"][1:], device=device)
        return torch.nn.functional.cross_entropy(logits[:-1].float(), labels_,
                                                 ignore_index=examples.IGNORED), None
    if example["kind"] == "bins":
        position, target = example["slot"]
        return losses.binned_loss(losses.binned_distribution(logits[position - 1], digit_ids),
                                  target, example["rule"]), None
    if example["kind"] == "tenths":
        return sum(losses.tokenized_brier(
            losses.tenths_distribution(logits[f - 1], logits[t - 1], digit_ids), o)
            for f, t, o in example["slots"]), None
    code_logits = logits[-1][torch.tensor(example["code_ids"], device=device)].float()
    if "logit_offsets" in example:   # logit adjustment (tuning.py): log level shares
        code_logits = code_logits + torch.tensor(example["logit_offsets"], device=device)
    target = code_logits.new_tensor(example["target"])
    rule = example["loss"]
    probabilities = code_logits.softmax(-1)
    if example["kind"] == "p_true":
        return losses.brier(probabilities[0], target), probabilities
    return losses.option_loss(code_logits, target, rule, example.get("levels"), example.get("loss_params")), probabilities


def loss_of(model, example: dict, digit_ids: torch.Tensor,
            anchor: anchoring.Anchor | None = None) -> torch.Tensor:
    """One example's loss, plus the anchor's penalty when there is one."""
    device = next(model.parameters()).device
    ids = torch.tensor([example["input_ids"]], device=device)
    logits = model(input_ids=ids).logits[0]
    loss, probabilities = target_loss(logits, example, digit_ids)
    if anchor is None or anchor.weight == 0:
        return loss
    with torch.no_grad(), model.disable_adapter():
        base_logits = model(input_ids=ids).logits[0]
    if probabilities is not None:
        penalty = anchoring.kl(anchor.codes_reference(base_logits[-1], example), probabilities)
    else:
        penalty = anchoring.sequence_kl(logits, base_logits, anchoring.reply_positions(example))
    return loss + anchor.weight * penalty


def validate(model, examples_: list[dict], digit_ids: torch.Tensor) -> dict:
    """Select checkpoints on validation loss. Smoothing is training-only, so
    the smoothed and regular log-loss runs both use the observed level here."""
    model.eval()
    total, scored = 0.0, []
    device = next(model.parameters()).device
    with torch.no_grad():
        for example in examples_:
            ids = torch.tensor([example["input_ids"]], device=device)
            logits = model(input_ids=ids).logits[0]
            if example.get("loss") == "smooth":
                example = {**example, "loss": "log"}
            elif example.get("loss", "").endswith("_smooth"):
                example = {**example, "loss": example["loss"].removesuffix("_smooth")}
            total += target_loss(logits, example, digit_ids)[0].item()
            if example.get("kind") == "codes":
                # A copy of the one row: a view would keep the whole [tokens x vocab]
                # logits of every validation example alive (that ran out of GPU memory).
                scored.append((example, logits[-1].float().clone()))
            del logits
    model.train()
    return {"validation_loss": total / max(len(examples_), 1),
            **tuning_.option_metrics(scored)}


def train_epoch(model, train: list[dict], digit_ids, anchor, optimizer, accumulate: int,
                label: dict, run: "Run") -> None:
    """One pass over train: gradients accumulated over `accumulate` examples (each
    weighted by its class weight, if any), clipped, then a scheduled optimizer step;
    validation every run.tuning.eval_every examples."""
    running = 0.0
    params = [p for p in model.parameters() if p.requires_grad]
    for step, example in enumerate(train, 1):
        # The last update of an epoch can contain fewer examples.
        batch_start = (step - 1) // accumulate * accumulate
        batch_size = min(accumulate, len(train) - batch_start)
        loss = loss_of(model, example, digit_ids, anchor) * example.get("weight", 1.0) / batch_size
        loss.backward()
        running += loss.item()
        if step % accumulate == 0 or step == len(train):
            if run.tuning.clip > 0:
                torch.nn.utils.clip_grad_norm_(params, run.tuning.clip)
            optimizer.step()
            run.scheduler.step()
            optimizer.zero_grad()
        run.seen += 1
        if step % (accumulate * 20) == 0:
            print(json.dumps({**label, "step": step, "train_loss": running / 20,
                              "lr": run.scheduler.get_last_lr()[0]}), flush=True)
            running = 0.0
        if run.tuning.eval_every and run.seen % run.tuning.eval_every == 0 and step < len(train):
            run.check(model, {**label, "step": step})


class Run:
    """What a training run carries between validation checks: the validation set,
    the best loss so far, where the best adapter goes, and the history."""

    def __init__(self, tuning: tuning_.Tuning, validation: list[dict], digit_ids, out: Path,
                 keeps: bool) -> None:
        self.tuning, self.validation, self.digit_ids, self.out = tuning, validation, digit_ids, out
        self.keeps, self.best, self.seen, self.history = keeps, float("inf"), 0, []
        self.scheduler = None

    def check(self, model, label: dict) -> None:
        """Score the validation set; keep the adapter if it is the best yet."""
        record = {**label, "examples_seen": self.seen,
                  **validate(model, self.validation, self.digit_ids)}
        self.history.append(record)
        print(json.dumps(record), flush=True)
        if self.keeps and record["validation_loss"] < self.best:
            self.best = record["validation_loss"]
            model.save_pretrained(self.out)
            record["kept"] = True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("variant", help="a variant (builders.VARIANTS), with an m_/s_ prefix "
                        "and a __tag suffix (a sweep's name for its settings) if wanted")
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--logs", type=Path, help="levels.json or Jev's logs, and the replies a variant needs")
    parser.add_argument("--levels", type=Path, help="pair ID to observed level: the option and P(True) "
                        "variants then read no logs")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--anchor-weight", type=float, default=0.5)
    parser.add_argument("--accumulate", type=int, default=16)
    parser.add_argument("--limit", type=int, help="pairs per split, for a smoke run")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--rank", type=int, default=32, help="LoRA rank (alpha is twice it)")
    parser.add_argument("--eval-every", type=int, default=0,
                        help="training examples between validation checks (0: once an epoch)")
    parser.add_argument("--schedule", choices=["constant", "cosine"], default="constant")
    parser.add_argument("--warmup", type=float, default=0.05)
    parser.add_argument("--clip", type=float, default=0.0, help="gradient-norm clip (0: none)")
    parser.add_argument("--class-weights", choices=["none", "sqrt"], default="none")
    parser.add_argument("--logit-adjust", action="store_true")
    parser.add_argument("--label-noise", type=float, default=0.0,
                        help="share of pairs (training and validation) given a wrong level")
    parser.add_argument("--train-fraction", type=float, default=1.0,
                        help="train on this share of the training pairs (a fixed subset)")
    parser.add_argument("--pseudo-beta", type=float, default=losses.PSEUDO_BETA,
                        help="the pseudospherical loss's exponent (option_b2p): >0, not 1")
    parser.add_argument("--seed", type=int, default=0,
                        help="the adapter's initialisation, the code orders and the example order")
    args = parser.parse_args()
    variant = builders.plain(args.variant)
    if variant not in builders.VARIANTS:
        parser.error(f"no variant {variant}; one of {', '.join(builders.VARIANTS)}")
    if args.pseudo_beta <= 0 or args.pseudo_beta == 1:
        parser.error("--pseudo-beta must be positive and not 1 (beta 1 is the log loss: option_b2l)")
    if not args.logs and not (args.levels and builders.observed_only(args.variant)):
        parser.error(f"{variant} needs --logs" if args.levels else "give --levels or --logs")
    levels = sources.answer_file(args.levels) if args.levels else None
    # This run's loss settings travel with its examples (losses.option_loss's params).
    loss_params = {"beta": args.pseudo_beta} if builders.B2_LOSSES.get(variant) == "pseudospherical" else None
    tuning = tuning_.Tuning(args.eval_every, args.schedule, args.warmup, args.clip,
                            args.class_weights, args.logit_adjust, args.label_noise)

    rows = json.loads(args.pairs.read_text())["articles"]
    split = {s: [r for r in rows if r["split"] == s][: args.limit] for s in ("train", "validation")}
    if args.train_fraction < 1:   # a learning curve: the same subset for every epoch
        keep = random.Random(12345).sample(split["train"], round(args.train_fraction * len(split["train"])))
        split["train"] = [r for r in split["train"] if r in keep]
    torch.manual_seed(args.seed)
    validation_ids = {r["id"] for r in rows if r["split"] == "validation"}
    start_from = None
    stacked = builders.prefix_of(args.variant) == builders.STACKED   # --base is the start
    if variant in builders.WARM_STARTS and not stacked:  # trained earlier, beside this one's output
        start_from = args.out.parent / (builders.prefix_of(args.variant)
                                        + builders.WARM_STARTS[variant])
        if not (start_from / "adapter_config.json").exists():
            parser.error(f"{variant} starts from {start_from}, which holds no adapter")
    shutil.rmtree(args.out, ignore_errors=True)  # never leave a stale adapter in place
    model, tokenizer = load(args.base, args.device, start_from, rank=args.rank)
    digit_ids = torch.tensor([examples.single_token(tokenizer, str(d)) for d in range(10)],
                             device=args.device)

    def made(pairs: list[dict], seed: int, phase: str) -> list[dict]:
        return builders.build(args.variant, pairs, args.logs, tokenizer, seed, validation_ids, phase,
                              levels=levels, loss_params=loss_params)

    anchor = None
    if variant in builders.ANCHORED:
        anchor = (anchoring.fit(model, made(split["validation"], 1, ""))
                  if variant.startswith(("option", "p_true"))
                  else anchoring.Anchor(weight=0.0))
        anchor.weight = args.anchor_weight
        print(json.dumps({"anchor": {"weight": anchor.weight,
                                     "option": _shown(anchor.option),
                                     "p_true": _shown(anchor.p_true)}}), flush=True)
    phases = ["warm", "tune"] if variant == "conftuner_k" else [""]
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    history = []
    for phase in phases:
        first = made(split["train"], 101 + 1000 * args.seed, phase)
        shares = tuning_.level_shares(first)
        validation = tuning_.apply(made(split["validation"], 1, phase), tuning, shares)
        if not first or not validation:
            parser.error(f"{args.variant} needs examples in both splits, check the pairs and label logs")
        run = Run(tuning, validation, digit_ids, args.out, keeps=phase == phases[-1])
        steps = args.epochs * -(-len(first) // args.accumulate)
        run.scheduler = tuning_.scheduler(optimizer, tuning, steps)
        run.check(model, {"phase": phase, "epoch": 0})   # the start counts as a candidate
        for epoch in range(1, args.epochs + 1):
            examples_ = first if epoch == 1 else made(split["train"], 100 + epoch + 1000 * args.seed, phase)
            train = tuning_.apply(examples_, tuning, shares)
            random.Random(epoch + 1000 * args.seed).shuffle(train)
            train_epoch(model, train, digit_ids, anchor, optimizer, args.accumulate,
                        {"phase": phase, "epoch": epoch}, run)
            run.check(model, {"phase": phase, "epoch": epoch, "train_examples": len(train)})
        history += run.history
    (args.out / "history.json").write_text(json.dumps(history, indent=1))
    return 0


def _shown(correction) -> list | None:
    """A fitted correction as JSON: temperature, then the biases."""
    return None if correction is None else [correction[0], correction[1].tolist()]


if __name__ == "__main__":
    raise SystemExit(main())
