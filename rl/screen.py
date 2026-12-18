"""The reasoning screen: short runs from RIGN option SFT, trained on the non-English pairs.

Every run starts from the same adapter: the English RIGN (thermometer log) option SFT,
after a short PRDO warm-up that teaches its post-rationale readout. Every run trains
with a fresh AdamW. What a run varies is a ReasoningRun (rl/recipes): the answer loss
and prompt, the rationale's reward and gradient share, the batches and their order.
The update itself is rl/reasoning.py's.

The earlier arm names still work and are translated once (rl/recipes/legacy.py):

    sft          the option prompt (A-D in a random order), RIGN; no reasoning at all
    sampled      PRDO: RIGN after four sampled rationales, no gradient on the rationales
    rps50 ...    RLOO on the rationales, rewarded by minus the RPS of the readout after each
    rign50 ...   the same, rewarded by minus its RIGN
    correct50 .. the same, rewarded 1 if the readout's most likely level is Jev's, else 0
    terra50 ...  sft's option-prompt RIGN, plus next-token loss on Terra's rationale (--terra),
                 where Terra's level agreed with Jev's; nothing is sampled in training
    terrapost50  sampled's RIGN after the model's own rationales, plus the same loss on Terra's
                 rationale: PRDO with imitation of Terra

The number is the reasoning share of the two gradient norms (reasoning.mix_gradients). At
100 the answer loss only sets the step's size: a step with no reasoning signal changes nothing.
A suffix (-shuffle, -reverse, -entropy, -entropyrev, -spread, -spreadrev) is the batch order.

Batches: a saved plan (rl/batch_plans/), or computed from prep's difficulty: the pairs
grouped by level and language and sorted within each group by how surprised the SFT
start's option readout is by Jev's level, evenly spaced pairs taken from each group,
then the groups interleaved (curriculum.plan). The warm-up's pairs are never used.

Three modes, all run by jobs/rl_judge/run.sh:

    python -m rl.screen prep --start SFT_ADAPTER --out OUT ...      difficulty, warm-up, preflight
    python -m rl.screen ARM ... --start OUT/adapter --prep OUT ...  earlier arm names (rl/recipes/legacy.py)
    python -m rl.screen --recipe MODULE --start OUT/adapter --prep OUT ...   a study's RUNS
    ... --dry-run   resolve the runs, their batches and inputs, print them, train nothing

Validation reads the English validation pairs both ways at each check: eval_draws sampled
rationales per pair then the 0-3 readout (the reasoning arms' trained readout), and the
A-D option readout averaged over its four cyclic orders (the SFT arm's). No gold data
is read here.
"""
import argparse
import json
import math
import random
import tempfile
import time
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import torch

from elicitation import examples, readout
from elicitation.option_readout import option_probabilities
from labels import sources
from model.lora import BASE, load
from model.vllm_rollouts import Server, hand_over
from rl import curriculum, prdo, reasoning, recipes
from rl.recipes import ReasoningRun
from rl.recipes import legacy as legacy_names
from rl.curriculum import SIZE

CHECKS = (0, 10, 25, 50, 100, 150, 200, 300, 400, 500)  # those before the last step, and the last step
SIGNALS = {"rps": "rps", "rign": "rign", "accuracy": "correct", "teacher": "teacher", None: None}


def difficulties(model, tokenizer, pairs, levels) -> dict[str, float]:
    found = option_probabilities(model, tokenizer, pairs)
    return {k: -torch.tensor(max(u[int(levels[k])], 1e-38)).log().item() for k, u in found.items()}


@torch.no_grad()
def validate(model, tokenizer, server, valid, heads, levels_ids, targets, draws, sampling):
    """Both readouts on the validation pairs. sampling: the server holds this model."""
    option = option_probabilities(model, tokenizer, valid)
    option_rows = [dict(id=k, readouts=[u], forced=[False]) for k, u in option.items()]
    result = {"option": prdo.scores(option_rows, targets)}
    rows = []
    if sampling:
        keys = [p["id"] for p in valid]
        groups = reasoning.draw(server, tokenizer, [heads[k] for k in keys], draws, 1000000)
        drawn = [(key, item) for key, group in zip(keys, groups) for item in group]
        probs = readout.read_after(model, [heads[key] + item[0] for key, item in drawn], levels_ids)
        rows = [dict(id=key, readouts=[p], forced=[f], tokens=len(seq))
                for (key, (_, seq, f)), p in zip(drawn, probs)]
        result["rationale"] = prdo.scores(rows, targets)
        result["rationale"]["tokens"] = sum(r["tokens"] for r in rows) / len(rows)
        result["rationale"]["at_cap"] = sum(r["forced"][0] and r["tokens"] >= 400 for r in rows) / len(rows)
    return result, dict(option=option_rows, rationale=rows)


def run(args, name, recipe, number, model, tokenizer, server, batches, valid, targets, out, checks, save=True):
    """Train one run on these batches from the loaded model, validating at checks."""
    traces = {}
    if recipe.needs_teacher:
        traces = {k: examples.token_ids(tokenizer, t + readout.CLOSE)
                  for k, t in sources.teacher_rationales(args.terra, targets).items()}
    direct = recipe.answer_prompt == "direct"
    rule = reasoning.RULES[recipe.answer_loss]
    out.mkdir(parents=True, exist_ok=False)
    levels_ids = readout.level_ids(tokenizer).to(model.device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=recipe.lr)
    rng = random.Random(recipe.seed)

    def head(pair):
        return examples.token_ids(tokenizer, readout.prompt_text(tokenizer, pair))

    heads = {p["id"]: head(p) for p in valid}
    # The run's own settings override the command's, so config.json says what this run did.
    (out / "config.json").write_text(json.dumps(dict(
        vars(args), arm=name, recipe=asdict(recipe), seed=recipe.seed, steps=recipe.steps,
        eval_draws=recipe.eval_draws, lr=recipe.lr, order=recipe.batch_plan, checks=sorted(checks),
        batches=[[p["id"] for p in b] for b in batches]), default=str))
    with tempfile.TemporaryDirectory() as cache, (out / "train_log.jsonl").open("w") as log, \
            (out / "validation.jsonl").open("w") as found:
        for step in range(len(batches) + 1):
            check = step in checks
            if not direct or (check and recipe.eval_draws):
                hand_over(model, server, Path(cache), number * 10000 + step)
            if check:
                start = time.monotonic()
                result, rows = validate(model, tokenizer, server, valid, heads, levels_ids, targets,
                                        recipe.eval_draws, recipe.eval_draws > 0)
                print(json.dumps(dict(step=step, seconds=time.monotonic() - start, **result, readouts=rows)),
                      file=found, flush=True)
                print(name, step, json.dumps(result), flush=True)
            if step == len(batches):
                break
            batch = batches[step]
            start = time.monotonic()
            if direct:
                record = reasoning.direct_update(
                    model, tokenizer, params, optimizer, batch, targets, rng, answer_rule=rule,
                    **(dict(heads={p["id"]: head(p) for p in batch}, traces=traces, share=recipe.rationale_share)
                       if recipe.needs_teacher else {}))
            else:
                prompts_ = [head(p) for p in batch]
                groups = reasoning.draw(server, tokenizer, prompts_, recipe.draws_per_pair,
                                        recipe.seed * 100000 + step * SIZE)
                record = reasoning.update(model, params, optimizer, batch, prompts_, groups, levels_ids, targets,
                                          answer_rule=rule, rationale=SIGNALS[recipe.rationale_reward],
                                          share=recipe.rationale_share, traces=traces)
            print(json.dumps(dict(step=step + 1, seconds=time.monotonic() - start,
                                  ids=[p["id"] for p in batch], **record)), file=log, flush=True)
    if save:
        model.save_pretrained(out / "adapter")


# prep's warm-up (PRDO: the RIGN readout after sampled rationales, no rationale gradient)
# and its preflight, two steps of each kind of run.
WARMUP = ReasoningRun(answer_loss="rign", answer_prompt="after_rationale")
PREFLIGHT = {"sft": ReasoningRun(answer_prompt="direct"),
             "sampled": WARMUP,
             "rps50": ReasoningRun(rationale_reward="rps", rationale_share=.5),
             "rign50": ReasoningRun(rationale_reward="rign", rationale_share=.5),
             "correct50": ReasoningRun(rationale_reward="accuracy", rationale_share=.5)}


def with_command(args, recipe, steps):
    """A prep recipe with this command's steps, order, seed, draws and learning rate."""
    return replace(recipe, steps=steps, batch_plan=args.order, seed=args.seed, eval_draws=args.eval_draws,
                   lr=args.lr)


def legacy(args, arm, steps=None):
    """An earlier arm name's settings, with this command's order, steps, seed and draws."""
    return legacy_names.from_arm(arm, args.order, args.steps if steps is None else steps, args.seed,
                            args.eval_draws, args.lr)


def prep(args, targets, train, valid, server):
    """The SFT start's difficulty on the training pairs, then the warm-up, then a preflight."""
    args.out.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load(args.base, args.device, start_from=args.start)
    model.eval()
    start = time.monotonic()
    difficulty = difficulties(model, tokenizer, train, targets)
    (args.out / "difficulty.json").write_text(json.dumps(difficulty))
    print(f"difficulty of {len(difficulty)} pairs in {time.monotonic() - start:.0f}s", flush=True)
    rng = random.Random(args.seed)
    warm = rng.sample(sorted(train, key=lambda p: p["id"]), args.warmup * SIZE)
    (args.out / "warmup_ids.json").write_text(json.dumps([p["id"] for p in warm]))
    batches = [warm[i:i + SIZE] for i in range(0, len(warm), SIZE)]
    run(args, "sampled", with_command(args, WARMUP, len(batches)), 0, model, tokenizer, server, batches, valid,
        targets, args.out / "warmup", {0, len(batches) // 2, len(batches)}, save=False)
    model.save_pretrained(args.out / "adapter")
    # Preflight: two steps of each kind of arm from the warm-up, nothing kept.
    exclude = {p["id"] for p in warm}
    trial = curriculum.plan(train, difficulty, targets, 2, exclude)
    for number, (arm, recipe) in enumerate(PREFLIGHT.items(), 1):
        del model
        torch.cuda.empty_cache()
        model, tokenizer = load(args.base, args.device, start_from=args.out / "adapter")
        model.eval()
        run(args, arm, with_command(args, recipe, 2), number, model, tokenizer, server, trial, valid[:8], targets,
            args.out / "preflight" / arm, {2}, save=False)
    print("preflight passed", flush=True)


def answer_entropy(args, pairs) -> dict[str, float]:
    """Entropy (nats) of the SFT start's option readout on these pairs. Unlike the
    difficulty, it never looks at Jev's level."""
    model, tokenizer = load(args.base, args.device, start_from=args.entropy_start)
    model.eval()
    found = option_probabilities(model, tokenizer, pairs)
    del model
    torch.cuda.empty_cache()
    entropy = {k: -sum(q * math.log(q) for q in u if q > 0) for k, u in found.items()}
    path = args.out / "entropy.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entropy))
    return entropy


def present(path: Path | None, adapter: bool = False) -> Path | None:
    """The path if it holds what it should (an adapter's config, or a file), else None."""
    if path is None:
        return None
    return path if (path / "adapter_config.json" if adapter else path).exists() else None


def resolve(args, runs: dict, train: list, targets: dict) -> dict:
    """Each run's batches, from its saved plan or computed order, once every input it
    needs is found: refuse before training anything if one is missing. The entropy order
    needs the SFT start's readout (computed here unless --dry-run)."""
    args.entropy_start, args.spread = present(args.entropy_start, adapter=True), present(args.spread)
    args.terra = present(args.terra)
    difficulty = json.loads((args.prep / "difficulty.json").read_text())
    exclude = set(json.loads((args.prep / "warmup_ids.json").read_text()))
    missing = []
    for name, r in runs.items():
        if r.needs_teacher and not args.terra:
            missing.append(f"{name}: Terra's rationales (--terra)")
        if r.batch_plan.startswith("entropy") and not args.entropy_start:
            missing.append(f"{name}: the SFT start's adapter for the entropy order (--entropy-start)")
        if r.batch_plan.startswith("spread") and not args.spread:
            missing.append(f"{name}: the pair spreads for the spread order (--spread)")
        if not r.computed_order and not (curriculum.PLANS / f"{r.batch_plan}.json").exists():
            missing.append(f"{name}: the batch plan rl/batch_plans/{r.batch_plan}.json")
    if missing:
        raise SystemExit("missing inputs:\n  " + "\n  ".join(missing))
    entropy = spread = None
    if any(r.batch_plan.startswith("entropy") for r in runs.values()) and not args.dry_run:
        # Each length picks its own pairs: read the union, so every run is ordered as it would be alone.
        needed = {}
        for steps in {r.steps for r in runs.values() if r.batch_plan.startswith("entropy")}:
            needed.update((p["id"], p) for b in curriculum.plan(train, difficulty, targets, steps, exclude) for p in b)
        entropy = answer_entropy(args, [needed[k] for k in sorted(needed)])
    if any(r.batch_plan.startswith("spread") for r in runs.values()):
        spread = json.loads(args.spread.read_text())
    plans = {}
    for name, r in runs.items():
        order = r.batch_plan
        if not r.computed_order:
            batches = curriculum.load_plan(order, train, r.steps)
            if overlap := {p["id"] for b in batches for p in b} & exclude:
                raise SystemExit(f"{name}: {order} uses {len(overlap)} of the warm-up's pairs")
        elif order.startswith("spread"):
            batches = curriculum.plan(train, {k: v for k, v in difficulty.items() if k in spread}, targets,
                                      r.steps, exclude, None, order == "spreadrev", spread)
        elif order.startswith("entropy") and entropy is None:   # a dry run: the pairs, not their order
            batches = curriculum.plan(train, difficulty, targets, r.steps, exclude)
        else:
            batches = curriculum.plan(train, difficulty, targets, r.steps, exclude,
                                      r.seed if order == "shuffle" else None, order in ("reverse", "entropyrev"),
                                      entropy if order.startswith("entropy") else None)
        plans[name] = batches
    return plans


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("arms", nargs="*", help="prep, or earlier arm names (sft sampled rps50 rign30 ...)")
    parser.add_argument("--recipe", help="a module defining RUNS (rl.recipes), instead of arm names")
    parser.add_argument("--train-pairs", required=True, type=Path)
    parser.add_argument("--valid-pairs", required=True, type=Path)
    parser.add_argument("--levels", required=True, type=Path, help="pair ID to Jev's level, both sets")
    parser.add_argument("--start", required=True, type=Path, help="the adapter every arm continues")
    parser.add_argument("--prep", type=Path, help="prep's output: difficulty.json and warmup_ids.json")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--seed", type=int, default=0, help="arm names: the shuffle and rationale seed")
    parser.add_argument("--steps", type=int, default=50, help="arm names: steps")
    parser.add_argument("--order", choices=recipes.ORDERS, default="curriculum",
                        help="arm names without an order suffix: the batch order")
    parser.add_argument("--entropy-start", type=Path,
                        help="the adapter whose option readout gives each pair's answer entropy "
                             "(the SFT start, as for the difficulty); ignored if absent")
    parser.add_argument("--spread", type=Path,
                        help="JSON of pair ID to the spread of its forecasts over repeated rationales "
                             "(rl.pair_features); the spread orders use only the pairs it covers")
    parser.add_argument("--terra", type=Path, help="Terra's rationales (labels.terra_reasoning), for teacher runs")
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--eval-draws", type=int, default=2, help="arm names: validation draws")
    parser.add_argument("--lr", type=float, default=1e-5, help="arm names: learning rate")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dry-run", action="store_true", help="print the resolved runs and batches, train nothing")
    args = parser.parse_args()
    targets = sources.answer_file(args.levels)
    train = sources.split_pairs(args.train_pairs, "train", targets)
    valid = sources.split_pairs(args.valid_pairs, "validation", targets)
    if not train or not valid:
        parser.error("need training and validation pairs with levels")
    if args.arms == ["prep"]:
        if args.dry_run:   # prep trains the warm-up: there is nothing to resolve without doing so
            parser.error("prep has no dry run: it computes the difficulty and trains the warm-up")
        prep(args, targets, train, valid, Server("http://localhost:8000"))
        return
    if bool(args.arms) == bool(args.recipe) or not args.prep or len(args.arms) != len(set(args.arms)):
        parser.error("either distinct arm names or --recipe, and --prep")
    runs = recipes.load(args.recipe) if args.recipe else {arm: legacy(args, arm) for arm in args.arms}
    plans = resolve(args, runs, train, targets)
    print(recipes.preview(runs), flush=True)
    for name, batches in plans.items():
        print(name, runs[name].batch_plan, "plan:",
              dict(Counter(curriculum.stratum(p, targets) for b in batches for p in b)), flush=True)
    if args.dry_run:
        return
    server = Server("http://localhost:8000")
    for number, (name, recipe) in enumerate(runs.items(), 1):
        model, tokenizer = load(args.base, args.device, start_from=args.start)
        model.eval()
        run(args, name, recipe, number, model, tokenizer, server, plans[name], valid, targets, args.out / name,
            set(CHECKS) | {len(plans[name])})
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
