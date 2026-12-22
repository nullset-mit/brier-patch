# Calibrating a headline judge

How accurately does a headline describe its article? This repository trains
Qwen3.5-2B to give a probability for each of four ratings. In this example
the most likely rating is **2 (quite accurate)**.

| 0 · Inaccurate | 1 · Quite inaccurate | 2 · Quite accurate | 3 · Accurate |
|---:|---:|---:|---:|
| 5% | 15% | 60% | 20% |

Suppose the judge gives level 2 a 60% chance on 100 headlines. If the
judge is **well calibrated**, we expect about 60 of them to receive level 2.
Training needs just **one observed rating per pair**.

[Try it on CPU](TRAINING.md) · [Train on your data](TRAINING.md#train-on-your-data) ·
[Reproduce the figures](analysis/README.md) ·
[How the losses work](CALIBRATION.md) · [Additional experiments](reports/calibration_methods.md)

## What worked?

Start with **supervised fine-tuning (SFT)**. Give the model four choices
and train it on the probability it assigns to each one.

1. Reading those probabilities directly worked better than asking the
   model to write its confidence.
2. The ranked ignorance score (RIGN) accounts for the order of the
   ratings. It gave the lowest raw log loss in our comparison of losses.
3. When we added reinforcement learning (RL), continuing to train the
   answer mattered more than which reward we used.

Jev, a model that rates each headline against its article, supplied the
labels for 2,507 English training pairs and 279 validation pairs from the
MFHHD dataset. Sections 1 and 2 report results on 1,000 separate gold pairs
with independent reference ratings from [HedBench](https://github.com/nullset-mit/hedbench).
Section 3 explores further training with RL and reports validation results.

## 1. How should we elicit probabilities?

**Ask the model to choose A–D**, one letter per level. At the first answer
position, take the probabilities of those letters, normalize them to sum
to one and map them back to levels 0–3. A single checkpoint trained with
log loss on these probabilities led on all three metrics.

We tried six ways to get a forecast from 40 saved SFT models (checkpoints).
**Accuracy** counts exact matches. **Log loss** penalizes assigning little
probability to the gold level. **Ranked probability score (RPS)** also
accounts for how far a prediction misses.

Each cell shows the best unscaled result for that method and metric on
the 1,000 gold pairs. Checkpoint counts vary because some models were
evaluated only a few ways. Different cells can have different winners.

| Common name | [Elicitation](https://aclanthology.org/2026.findings-acl.1671.pdf#page=2) | Levels | Format | Checkpoints | Log loss ↓ | Accuracy ↑ | RPS ↓ |
|---|---|---|---|---:|---:|---:|---:|
| [First-token probabilities](https://arxiv.org/abs/2210.12353)² | Token probabilities | All | A–D together | 40 | **0.753** | **68.2%** | **0.255** |
| [P(True)](https://arxiv.org/abs/2207.05221) | Token probabilities | All | True/false per level | 34 | 1.063 | 57.0% | 0.418 |
| [Self-consistency](https://arxiv.org/abs/2203.11171) | Sampling | All | Vote shares from 10 answers | 37 | 0.831 | 67.0% | 0.274 |
| [Verbalized distribution](https://arxiv.org/abs/2410.06707) | Verbalized | All | Four probabilities | 34 | 1.178 | 55.1% | 0.402 |
| [Verbalized confidence](https://aclanthology.org/2023.emnlp-main.330/) | Verbalized | Top 1 | One number from 0 to 1 | 34 | 1.354 | 64.8% | 0.388 |
| Binned confidence¹ | Verbalized | Top 1 | 10 bins (5%, 15%, …, 95%) | 29 | 0.984 | 65.7% | 0.325 |

<a href="reports/elicitation_sft_dots.png"><img src="reports/elicitation_sft_dots.png" width="820" alt="Log loss, accuracy and RPS for every SFT checkpoint evaluated with each of the six readouts."></a>

Each dot is one checkpoint. In the *Levels* column, **All** means we get a
probability for each level. **Top 1** gives confidence in the chosen level
only. We split the rest equally for scoring, so level 2 at 85% gives
`[0.05, 0.05, 0.85, 0.05]`.

¹ With **binned confidence**, the model chooses one of ten values by writing
a single digit, such as `8` for 85%.

² Reading the letter probabilities skips the model's written answer. [Wang et al. (2024)](https://arxiv.org/abs/2402.14499)
found the two often disagree in instruction-tuned models. Our numbers point the same way, though
the prompts differ: the log-loss SFT model is 67.1% accurate from the A–D readout (Section 2) and
60% exact when it writes its answer on HedBench's plain-answer prompt
([details](reports/calibration_methods.md#what-if-we-only-need-one-answer)).

[Scores by checkpoint](reports/elicitation.csv) · [Scoring and inclusion rules](analysis/README.md#six-elicitation-methods) · [Winning recipes](analysis/README.md#which-sft-recipe-won-each-cell)

## 2. Which loss should we train on?

When the observed level is 2, predicting 3 is a smaller mistake than
predicting 0. We can use that ordering by turning the four levels into
three yes/no questions. Is the rating at most 0? At most 1? At most 2?
For level 2 the answers are `[0, 0, 1]`.

A **multiway** loss scores the four levels together. A **thermometer**
loss scores each of the three questions and sums the losses.

| Loss family | Multiway | Thermometer |
|---|---|---|
| Logarithmic | Log loss | Ranked ignorance score (RIGN) |
| Quadratic | Brier score | Ranked probability score (RPS) |

**RIGN gave the lowest raw log loss.** After temperature scaling, RPS,
log loss and RIGN were within 0.003 of each other. Temperature scaling
adjusts how concentrated the forecast is while keeping the same top choice.

We evaluate every training loss using ordinary log loss on the gold pairs.
Each row is one English training run from the base model. Section 1 also
included other seeds and schedules, which is why its best log loss is lower.

| Score | Targets | Exponent | Smoothing | Raw log loss ↓ | Temperature-scaled log loss ↓ | Accuracy ↑ |
|---|---|---:|---|---:|---:|---:|
| Log | Multiway | | None | 0.797 | 0.769 | 67.1% |
| Log | Multiway | | 7.5% | 0.804 | 0.802 | **67.6%** |
| Log | Thermometer (RIGN) | | None | **0.772** | 0.771 | 66.7% |
| Log | Thermometer (RIGN) | | 7.5% | 0.861 | 0.844 | 65.5% |
| Brier | Multiway | | None | 0.810 | 0.790 | **67.6%** |
| Brier | Thermometer (RPS) | | None | 0.776 | **0.768** | 65.1% |
| Brier | Thermometer (RPS) | | 7.5% | 0.793 | 0.787 | 67.5% |
| Spherical | Multiway | 2 | None | 0.851 | 0.794 | 67.5% |
| Boosting | Multiway | 0.5 | None | 0.852 | 0.796 | 65.2% |

<a href="reports/judge_option_losses_arrows.png"><img src="reports/judge_option_losses_arrows.png" width="780" alt="Each arrow starts at the raw log loss and points to the temperature-scaled log loss at the same accuracy."></a>

Each arrow goes from raw to temperature-scaled log loss at the same
accuracy. We fit a temperature on half of the gold pairs and applied it
to the other half, then swapped halves.

With **7.5% smoothing**, the training target gives the observed level
92.5% probability and each other level 2.5%. The **exponent** controls
the shape of the pseudospherical loss used for the last two rows.

[Scores and temperatures](reports/judge_option_losses.csv) · [Training budgets and caveats](reports/calibration_methods.md#option-sft-from-base) · [Worked example](CALIBRATION.md#scoring-an-ordered-forecast)

## 3. Can reinforcement learning improve the forecasts?

**The three rewards gave similar results when we kept training the answer.**
Each lowered validation RIGN by about 0.03 compared with continuing direct
option SFT. The 95% intervals include zero, so the advantage is uncertain.

### What changes during training?

We first trained the judge on English pairs using RIGN. A 25-step warm-up
then taught it to answer after writing an explanation (a *rationale*).
Every row starts from that checkpoint.

PRDO and the two-stage "calibrate, then reinforce" recipe come from
[Gao et al. (2026)](https://arxiv.org/abs/2609.38850). The name RLCD comes from
[TypeSafe AI](https://typesafe.ai/), whose training procedure for Jev is unpublished; our RLCD
runs are our own implementation of rewarding rationales with a proper score, not TypeSafe's method.

| Training method | What the model learns |
|---|---|
| Direct option SFT | Predict the four probabilities immediately. |
| Post-rationale distribution optimization (PRDO) | Predict the probabilities after each sampled rationale, holding its text fixed. |
| Reinforcement learning with verifiable rewards (RLVR) | Favor rationales that lead to a correct top choice. |
| Reinforcement learning for calibrated decisions (RLCD) | Favor rationales that lead to a good forecast, measured by low RIGN or RPS (our implementation; see note above). |
| Terra distillation | Imitate explanations from a teacher model, Terra, when it agrees with Jev's label. |

The warm-up uses PRDO. In the RL runs we then reward the rationale, as in
the second stage of [Gao et al. (2026)](https://arxiv.org/abs/2609.38850v1).
At **50% rationale share**, the rationale and RIGN answer gradients have equal size. At
**100%**, the rationale alone sets the direction of the update.

### Does the model need to reason at evaluation?

We trained for 300 additional steps in random order, with eight non-English
pairs per step and no repeats. We then scored each model on the 279 English
validation pairs. **After reasoning** averages the scores of four separate
rationales per pair. **Direct answer** reads the A–D probabilities immediately.

Lower **validation RIGN** is better. The three RL rows use a 50% rationale
share. Terra uses 50% with the answer loss and 100% without it.

| Training method | After reasoning | Direct answer |
|---|---:|---:|
| Starting checkpoint | 0.824 | 0.704 |
| Direct option SFT | 0.723 | 0.680 |
| PRDO | 0.665 | 0.662 |
| RLVR (accuracy) | 0.650 | **0.649** |
| RLCD (RIGN) | 0.653 | 0.652 |
| RLCD (RPS) | **0.649** | 0.656 |
| Terra distillation (with answer loss) | 0.679 | 0.676 |
| Terra distillation (without answer loss) | 0.765 | 0.736 |

For the three RL runs, generating an explanation at evaluation changed
mean RIGN by at most 0.008. Dropping the answer gradient during training
had a larger effect. RIGN after reasoning rose to 0.801 for RLVR, 0.736
for RLCD (RIGN) and 0.773 for RLCD (RPS). Terra also scored better with
the answer gradient on both prompts.

<a href="reports/reasoning_grid.png"><img src="reports/reasoning_grid.png" width="950" alt="Validation RIGN with and without the answer loss. All three RL rewards and Terra distillation scored better with the answer loss, both after reasoning and when answering directly."></a>

Dotted lines mark the starting scores. Bars show 95% paired bootstrap
intervals for changes from that start, shifted onto the RIGN scale.

### How sensitive are the results?

- **Training data.** Direct SFT and the reasoning runs shared only 1,148 of
  2,400 training pairs. Differences can reflect the pairs as well as the
  method. [Use a shared batch list](TRAINING.md#compare-reasoning-objectives)
  to control for this in a new study.
- **Reward.** At 50%, RLCD (RPS) had the lowest RIGN after reasoning.
  Its difference from direct SFT answering immediately was −0.031
  (95% paired interval −0.078 to +0.015).
- **Rationale share.** The [share sweep](reports/gradient_mix.png) showed
  no consistent trend below 100%. Of 19 comparisons after reasoning
  against direct SFT, only RLVR at 90% had an interval entirely below zero
  (−0.056, 95% interval −0.109 to −0.010). We did not adjust for multiple
  comparisons, so this result is exploratory.
- **Batch order.** [Ordering pairs](reports/reasoning_orders.png) by
  difficulty, answer entropy or variation across rationales gave no
  consistent advantage over random order.

[Selected runs](reports/reasoning_runs.csv) · [Comparisons on gold pairs](reports/calibration_methods.md#shorter-runs-after-reasoning) · [How reasoning learns](CALIBRATION.md#how-reasoning-learns)
