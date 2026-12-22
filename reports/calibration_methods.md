# Additional experiments on headline accuracy

The [main results](../README.md) compare ways to read probabilities, train
on ordered ratings and reward reasoning. These experiments answer three
practical questions about Qwen3.5-2B on English article–headline pairs.

- [How long should I train?](#option-sft-from-base)
- [Should I ask the model to explain its answer?](#immediate-answer-or-one-rationale)
- [Can the model learn to state its confidence?](#written-confidence-improved-in-the-format-we-trained)

We train on 2,507 pairs rated by Jev and use 279 more for **validation**.
The **gold** results use 1,000 separate pairs with HedBench reference
ratings. Accuracy measures exact agreement. Lower losses mean better
probability forecasts. The [scoring guide](../CALIBRATION.md) works
through the metrics for one example.

## Option SFT from base

**Give a new training loss at least one full epoch before ranking it.**
Supervised fine-tuning (SFT) teaches the model to choose among four
ratings. Each row below starts from the same base model and uses a
different loss on the option probabilities.

We checked progress every 500 training examples and at the end of each
epoch. The table shows **raw log loss on the English validation pairs**.
The last two columns give the lowest value seen up to that point.

| Training loss | At 500 examples | At 2,500 | Best through epoch 1 | Best through epoch 2 |
|---|---:|---:|---:|---:|
| Log | 0.739 | 0.695 | 0.695 | 0.683 |
| Log + 7.5% smoothing | 0.818 | 0.736 | 0.736 | 0.728 |
| RIGN | 0.808 | 0.652 | 0.652 | 0.652 |
| RIGN + 7.5% smoothing | 0.836 | 0.728 | 0.723 | 0.681 |
| Brier | 0.793 | 0.800 | 0.750 | 0.659 |
| RPS | 0.855 | 0.643 | 0.643 | 0.643 |
| RPS + 7.5% smoothing | 0.865 | 0.723 | 0.723 | 0.652 |
| Boosting | 0.821 | 0.695 | 0.695 | 0.695 |
| Spherical | 0.820 | 0.724 | 0.715 | 0.699 |

Ranked probability score (RPS) gave one of the highest losses at 500
examples and the lowest at 2,500. Brier improved by another 0.092 in
the second epoch. One epoch took 157 optimizer updates with gradients
accumulated over 16 examples.

For [the gold comparison](../README.md#2-which-loss-should-we-train-on)
we chose each checkpoint by its own validation objective. Log and Brier
had four epochs, boosting had three and the other runs had two. All
nine selected checkpoints fell within the first two epochs. We only
evaluated those checkpoints on gold. Small gaps between single runs
can reflect seed variation.

### What does temperature scaling change?

A temperature above 1 softens the probabilities and one below 1 sharpens
them. Neither changes which level is most likely. We fit a temperature
on half the gold pairs and score the other half, then swap halves.

The ranked ignorance score (RIGN) needed little adjustment. Its mean
fitted temperature was 1.08, compared with 1.36 for log loss, 1.20 for
RPS and 1.31 for Brier. The smoothed log-loss model needed sharpening
in both folds. Its log loss barely changed (0.804 to 0.802). Smoothing
mixes in a fixed amount of uniform probability, which scaling the log
odds cannot generally undo.

[Scores and temperatures](judge_option_losses.csv) · [Figure](judge_option_losses_arrows.png)

## Immediate answer or one rationale?

**Each model did better on the prompt it trained with.** Option SFT
scores the probabilities of A–D immediately. Post-rationale distribution
optimization ([PRDO](https://arxiv.org/abs/2609.38850)) scores the probabilities of 0–3 after the model
writes an explanation. Reinforcement learning for calibrated decisions
([RLCD](../README.md#what-changes-during-training)) also rewards explanations that lead to a good forecast.

We tried both prompts on the same 1,000 gold pairs. Each cell gives
**accuracy / temperature-scaled log loss**. We used the first explanation
per pair and fit temperatures separately for each prompt on identical folds.

| Training from base | First-token A–D | After reasoning, 0–3 |
|---|---:|---:|
| Option SFT, log | **67.1% / 0.769** | 61.5% / 0.883 |
| PRDO log, 400 steps | 61.9% / 0.920 | **64.3% / 0.834** |
| PRDO RPS, 300 steps | 61.7% / 0.887 | **63.9% / 0.786** |
| PRDO RIGN, 300 steps | 60.3% / 0.904 | **64.4% / 0.800** |
| PRDO log, 300 steps → RLCD, 100 more | 60.9% / 0.907 | **65.8% / 0.784** |

The prompts also differ in wording and answer tokens, so the comparison
cannot isolate the effect of generating an explanation. In a separate
validation experiment we kept the prompt and digits fixed. After a common
reasoning warm-up, training with an empty explanation gave 0.280 RPS and
training with sampled explanations gave 0.281.

### Shorter runs after reasoning

Starting from the base model, we trained on eight pairs per step with
four rationales per pair. We then sampled one rationale per gold pair.
**Forced marker** is the share of replies where the model left the
reasoning section open and the evaluator had to close it to read the answer.

| Training | Accuracy | Raw log ↓ | Scaled log ↓ | Raw RPS ↓ | Forced marker |
|---|---:|---:|---:|---:|---:|
| PRDO log, 300 steps | 65.7% | 0.8255 | 0.8016 | 0.2833 | 18.0% |
| PRDO RPS, 300 steps | 63.9% | **0.8000** | 0.7861 | 0.2778 | 6.3% |
| PRDO RIGN, 300 steps | 64.4% | 0.8359 | 0.8002 | 0.2882 | 7.8% |
| PRDO log, 300 steps → RLCD, 100 more | **65.8%** | 0.8235 | **0.7844** | **0.2727** | 18.9% |

Training with RPS reduced raw log loss compared with PRDO log, at the
cost of 18 fewer exact matches. The paired 95% interval for the loss
difference was −0.045 to −0.006. Adding 100 RLCD steps to PRDO log
gained one exact match and reduced scaled log loss by 0.017 (interval
−0.042 to +0.008). These intervals use 3,000 bootstrap samples of gold
pairs with fitted temperatures held fixed. They omit variation across
seeds and generated explanations.

### What if we sample four explanations?

We scored four rationales separately on each gold pair and averaged the
scores. All rows use the same reasoning prompt. Losses here use raw
probabilities. RLVR rewards a correct answer.

| Start and training | Accuracy ↑ | Four-level Brier ↓ | RPS ↓ | Log loss ↓ |
|---|---:|---:|---:|---:|
| Base | 39.9% | 0.833 | 0.647 | 1.836 |
| Base → RLVR | 59.8% | 0.767 | 0.504 | 3.664 |
| **Base → PRDO log** | 64.3% | **0.478** | **0.293** | **0.867** |
| Option SFT | 61.3% | 0.520 | 0.324 | 0.976 |
| SFT → PRDO Brier | **67.6%** | 0.568 | 0.323 | 1.446 |
| SFT → PRDO log | **67.6%** | 0.609 | 0.345 | 1.895 |
| SFT → RLCD stage 2 | 66.8% | 0.586 | 0.332 | 1.454 |

Starting PRDO from option SFT improved accuracy while worsening Brier
and log loss compared with SFT alone on this prompt. Both stages used
the same 2,507 pairs, so the results could partly reflect overfitting.

### What if we only need one answer?

The [HedBench benchmark](https://github.com/nullset-mit/hedbench/blob/main/reports/judge_training.md)
asks for a single rating. Ordinal agreement (Krippendorff's α) gives
partial credit for near misses. The probability metric uses vote shares
from sampled answers on 100 balanced pairs, with 0 for Jev and 1 for
uniform guessing.

| Judge | Ordinal α ↑ | Exact match ↑ | Raw log-loss skill ↓ |
|---|---:|---:|---:|
| Base | 0.16 | 32% | 0.84 |
| Option SFT | 0.65 | 60% | **0.40** |
| Option SFT + Brier PRDO | **0.74** | **67%** | 0.47 |

Option SFT's 60% exact match comes from the same checkpoint as the 67.1%
in the README's loss table, read from its written answer instead of the
A–D probabilities.

[Run the benchmark recipe](../TRAINING.md#run-the-benchmark-recipe)

## Written confidence improved in the format we trained

If the model says “level 2, 85% confident,” we can check how often its
choice was correct. We still need a way to divide the remaining 15%
among levels 0, 1 and 3 to score a four-level forecast.

These methods reward the text the model writes.

- [Rewarding Doubt](https://arxiv.org/abs/2503.02623) keeps the answer
  fixed. Our version rewards a confidence between 0 and 1 with a clipped
  log score.
- [RLCR](https://arxiv.org/abs/2507.16806) rewards both a correct answer
  and a good confidence estimate. The model can change both. A KL
  penalty limits how far it moves from the starting model.
- [Multi-answer RLCR](https://arxiv.org/abs/2603.24844) rewards several answers, each with a
  confidence, using correctness minus a multi-answer Brier penalty. Our adaptation asks for one
  probability per level instead, and with one correct level our reward is `1 − Brier/4`.

The table reports **binary Brier loss** for whether the chosen level
matched Jev's label at the first and last validation checks.

| Run | Pairs | Initial | Last |
|---|---:|---:|---:|
| RLCR Brier, KL 0.05 | 279 | 0.300 | 0.267 |
| RLCR Brier, no KL | 279 | 0.320 | **0.187** |
| RLCR log, no KL | 279 | 0.310 | 0.271 |
| Rewarding Doubt, no KL | 276 | 0.292 | 0.209 |

The checks could lag training by one adapter update, so the endpoints
are approximate. The lower confidence losses did not translate into a
clear advantage over option SFT on four-level gold log loss after fitting
temperature and level biases. In the final Multi-answer RLCR validation check,
the model's highest probability was 1.0 on 175 pairs and 0.5 on the
other 104.

### GRPO changes which examples contribute to training

[Group relative policy optimization (GRPO)](../rl/grpo.py) compares each
sampled reply with the mean reward for the same pair. If all rewards are
identical, the group gives no training signal. We counted the groups kept
over one pass from option SFT, without a KL penalty.

| Method from option SFT, no KL | Pairs presented | Pairs retained for an update |
|---|---:|---:|
| RLVR | 2,507 | 695 (28%) |
| RLCR Brier | 2,507 | 2,329 (93%) |
| Multi-answer RLCR | 2,507 | 1,260 (50%) |
| PRDO, one complete pass | 2,507 | 2,507 (100% by design) |

RLCR kept 1,608 groups where the replies agreed on correctness but
differed in confidence. This explains much of its higher retention.
Level 3 accounts for 1,302 of 2,507 training pairs. These runs lack
retention counts by level, so we cannot tell whether filtering increased
the imbalance.

## Where the numbers came from

The [option scores](judge_option_losses.csv) identify all nine SFT runs.
Their validation histories live in
`../runs/judge_training/<run>/out/adapters/<model>/history.json`.
The other experiments use the following job folders.

| Run | Experiment |
|---|---|
| `20261217-123222`, `20261217-123437` | RLCR Brier with and without KL |
| `20261218-125704`, `20261218-130335` | Option SFT after reasoning and RLVR from SFT, then RLCR log without KL |
| `20261218-130538` | PRDO Brier and log from option SFT |
| `20261218-143510` | Base, RLVR from base and PRDO log from base |
| `20261220-061506`, `20261220-063239`, `20261220-070414` | Multi-answer RLCR, Rewarding Doubt and RLCD stage 2 respectively |
| `20261221-014435` | PRDO log from base at 300 steps, before and after 100 steps of RLCD |
| `20261221-014408` | PRDO with RPS and RIGN from base |

Within each job's `out/` folder, the reasoning results use
`eval/<model>/post_rationale.json`. For log loss we floor rounded
probabilities at `1e-6` and renormalize. The confidence results use
`<model>/validation.jsonl`. The retention counts sum `attempted_groups`
and `kept_groups` in `<model>/train_log.jsonl`.
