# How the judge learns probabilities

The judge predicts a distribution across four levels of headline accuracy.
A single rating tells us how to score that forecast. Over many pairs, we
want the model's probabilities to match how often each rating occurs.

[Training guide](TRAINING.md) · [Results](README.md) · [Loss functions](scoring/losses.py)

## From four options to a forecast

The prompt assigns a letter A–D to each level. At the first answer position,
we select the four corresponding logits (the model's scores before
normalization). A softmax turns them into probabilities. We put them back
in level order because the letters are shuffled during training.

Take the [README example](README.md). The forecast is
`p = [0.05, 0.15, 0.60, 0.20]` and the observed level is `y = 2`.
The target vector is `[0, 0, 1, 0]`.

- **Log loss** is `−log p[y] = −log(0.60) ≈ 0.511`. Its gradient with
  respect to the four logits is `p − target`, or `[0.05, 0.15, −0.40, 0.20]`.
  One observation gives a training signal to all four options.
- **Brier loss** sums the squared differences between the forecast and
  the target, giving `0.05² + 0.15² + 0.40² + 0.20² = 0.225`.

## Scoring an ordered forecast

A rating of 3 is closer to 2 than a rating of 0 is. To reflect that
distance, score the cumulative probability at each boundary between levels.

| Question | Forecast | Observed for level 2 |
|---|---:|---:|
| Is the level at most 0? | 0.05 | 0 |
| Is it at most 1? | 0.20 | 0 |
| Is it at most 2? | 0.80 | 1 |

- **Ranked probability score (RPS)** sums the three squared errors,
  `0.05² + 0.20² + (0.80 − 1)² = 0.0825`.
- **Ranked ignorance score (RIGN)** sums the three binary log losses,
  `−log(0.95) − log(0.80) − log(0.80) ≈ 0.498`. The code calls this
  [`thermometer_log`](scoring/losses.py).

All four losses are strictly proper. The true distribution minimizes
expected loss. For the ordered scores this follows because each binary
loss is minimized at the true event probability, and the three cumulative
probabilities determine all four level probabilities.

## How reasoning learns

A *rationale* is an explanation the model writes before choosing a level.
After each rationale, the [readout](elicitation/readout.py) takes the four
digit logits at the answer position. There are two ways to learn from
the resulting forecast.

1. **Use the explanation.** Post-rationale distribution optimization
   ([PRDO](https://arxiv.org/abs/2609.38850)) treats the sampled words as fixed. The model still attends to
   them when it predicts the answer. Backpropagation through that prediction
   updates the weights that process those words. The [gradient test](tests/test_prdo.py)
   checks that the loss reaches an earlier input embedding.
2. **Choose better explanations.** Reinforcement learning can also make
   useful rationales more likely. RLCD rewards a low RIGN or RPS. RLVR
   rewards a correct top choice. For each pair, we compare each of four
   rationales with the mean reward of the other three. This is the
   [leave-one-out baseline](rl/reasoning.py).

For input `x`, let `r` be a sampled rationale, `L` its forecast loss and
`b` a baseline independent of that draw. The gradient of expected loss is

```text
E[ gradient(L with r fixed) + (L − b) × gradient(log P(r | x)) ]
```

This split into a pathwise term and a score-function term with a leave-one-out
baseline follows Section 3.1 of [Gao et al. (2026), v1](https://arxiv.org/abs/2609.38850v1).

PRDO uses the first term. The second is the REINFORCE estimate for choosing
the rationale when the reward is `−L`. A loss below the baseline encourages
that rationale. Only tokens the model sampled receive this credit. The
trainer can supply a missing closing marker so it can still score the answer.

## Mixing two gradients by norm share

The [reasoning comparison](README.md#3-can-reinforcement-learning-improve-the-forecasts)
varies the strength of the two signals. Let `a` be the answer gradient,
`g` the rationale gradient and `s` the requested rationale share. The
[training loop](rl/reasoning.py) combines the batch gradients before
clipping the norm at 1 and applying AdamW.

```text
combined = (1 − s) × a + s × (norm(a) / norm(g)) × g
```

At 50%, the two contributions have equal norms before addition. At 100%,
the answer gradient still sets the scale, while the rationale gradient
alone sets the direction. If the batch gives no rationale signal, the
trainer uses the answer gradient alone below 100% and skips the step at 100%.
