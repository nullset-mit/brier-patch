# Reproduce the judge figures

Run the commands from `judge/`. The [README](../README.md) figures use
the CSVs in [reports/](../reports/). **A CPU, NumPy and Matplotlib are
enough to redraw them.** You can do this without model weights, training
logs or the MFHHD dataset.

```bash
python -m pip install numpy matplotlib
python -m analysis.compare_readouts
python -m analysis.option_losses
python -m analysis.order_report
```

| Command | Input in `reports/` | Figures |
|---|---|---|
| `compare_readouts` | [Elicitation scores](../reports/elicitation.csv) | [Six elicitation methods](../reports/elicitation_sft_dots.png) |
| `option_losses` | [Option SFT scores](../reports/judge_option_losses.csv) | [Raw and scaled log loss](../reports/judge_option_losses_arrows.png) |
| `order_report` | [Validation scores](../reports/reasoning_checks.csv) and [paired differences](../reports/reasoning_comparisons.csv) | [Answer loss](../reports/reasoning_grid.png), [rationale share](../reports/gradient_mix.png) and [batch order](../reports/reasoning_orders.png) |

## Recompute scores from logs

Add `--from-logs` to any of the three commands to **replace its CSVs and
redraw its figures**. This requires the corresponding run folders in
`../runs/judge_training/`, which are separate from this repository.

- **Elicitation and option losses** use the [training environment](../TRAINING.md#set-up-python)
  and [MFHHD data](../TRAINING.md#use-the-mfhhd-dataset). The elicitation
  command reads the method, model and run listed in each CSV row. Use
  `python -m analysis.compare_readouts --rescan` to select the latest
  successful full evaluation of each combination. Set `REFRESH=1` to
  bypass the prediction cache in `analysis/logs/`. The nine loss settings
  are listed in [`RECIPES`](option_losses.py).
- **Reasoning** requires SciPy and the validation labels in
  `labels/data/screen_levels.json`. Run `python -m analysis.reasoning_runs`
  to check the batches, validation IDs, sample counts and scores without
  writing any figures.

### Select reasoning runs

Edit [reasoning_runs.csv](../reports/reasoning_runs.csv), then run
`python -m analysis.order_report --from-logs`. Each row identifies one
experiment (`arm`) inside a job folder (`run`). For example, the SFT
baseline trained for 614 steps, and the report uses step 300 to match the
other runs. Set its `step` to 200 to compare with that checkpoint instead.

| Column | Meaning |
|---|---|
| `seed`, `steps` | Training seed and total steps, checked against the saved configuration |
| `step` | Checkpoint to use for plotted points and comparisons |
| `start` | Set to `yes` to include the initial predictions in the pooled starting score |
| `roles` | Space-separated figure names (`grid`, `shares`, `orders`) and comparison roles (`vs_sft`, `sft_baseline`) |

Use one `sft_baseline` whenever a row has `vs_sft`. The report compares
both ways of answering against that baseline's direct prediction.
For each pair, we score each explanation separately and average the scores.
We resample the 279 pairs together across methods 5,000 times to get a
95% paired bootstrap interval. These intervals measure variation across
pairs. They do not capture variation across training seeds.

## Compare new runs

To compare a [new study](../TRAINING.md#compare-reasoning-objectives)
separately, replace `RUN` with the job directory name. The example uses
the `forecast` and `correctness` runs from the training guide.

```bash
python -m analysis.compare_runs ../runs/judge_training/RUN \
  --baseline forecast --out /tmp/judge-comparison
```

The command reads `out/screen/<name>/` and uses the same validation labels
as the reasoning report. It writes `comparison.csv` and `comparison.png`
with the final RIGN of each run relative to the baseline. Negative values
favor the new run. Check `same_batches` before attributing the difference
to the training method.

## Six elicitation methods

The [README table](../README.md#1-how-should-we-elicit-probabilities)
and plot use 40 supervised checkpoints, including Terra distillation.
The [full CSV](../reports/elicitation.csv) covers 66 English-only Qwen
checkpoints, including PRDO and RL. Each row is one checkpoint evaluated
one way on all 1,000 gold pairs. We exclude merged duplicates, runs trained
on other datasets or languages, and runs requiring the labeler's own
probabilities or vote shares.

| CSV method | Elicitation | Levels | How we get the forecast |
|---|---|---|---|
| `option` | Token probabilities | All | Normalize A–D at the first answer token and average over option orders. |
| `p_true` | Token probabilities | All | Ask “Is this level correct?” for each level and normalize the four [P(True)](https://arxiv.org/abs/2207.05221) scores. |
| `sampled` | Sampling | All | For [self-consistency](https://arxiv.org/abs/2203.11171), count ten answers and keep all four vote shares. Add half a vote per level before normalizing. |
| `verbalized` | Verbalized | All | Ask for a [full distribution](https://aclanthology.org/2025.naacl-long.2.pdf#page=3) in JSON. |
| `stated_confidence` | Verbalized | Top 1 | Ask for a level, then [ask for confidence](https://aclanthology.org/2023.emnlp-main.330.pdf#page=4) in that answer from 0 to 1. |
| `stated_binned` | Verbalized | Top 1 | Same follow-up, restricted to 0.05, 0.15, …, 0.95. |

For both top-1 methods, [the scorer](analyze.py) divides the remaining
probability equally among the other three levels. The [evaluation after
reasoning](../reports/calibration_methods.md#immediate-answer-or-one-rationale)
uses a separate prompt.

- **Log loss** averages the negative natural log probability of the gold
  level. We floor probabilities at `1e-6` and renormalize for this metric.
- **Accuracy** measures how often the model's chosen level matches the
  gold level, even when the model reports low confidence in its choice.
- **RPS** averages the sum of three squared errors per pair, from 0 for a
  perfect prediction to 3 for a certain prediction at the opposite extreme.
- **Missing replies** count as incorrect and receive uniform probabilities
  for both losses. The `parsed` column counts readable replies.

### Which SFT recipe won each cell?

The rows describe how we asked the model for probabilities. The cells
describe how we trained the best checkpoint for each metric.

| Method | Best log loss | Best accuracy | Best RPS |
|---|---|---|---|
| First-token probabilities | Options, log loss | Options, log loss | Options, log loss |
| P(True) | P(True), Brier loss | Options then Terra reasoning | P(True), Brier loss with KL penalty |
| Self-consistency | Terra reasoning | Confidence bins, log loss | Terra reasoning |
| Verbalized distribution | Write probabilities | Options, spherical loss | Options, Brier loss |
| Verbalized confidence | Write probabilities | Confidence bins, log loss | Confidence bins, Brier loss |
| Binned confidence | Confidence bins, log loss | Confidence bins, log loss | Confidence bins, log loss |

- **Write probabilities** teaches the model to write the base model's
  calibrated forecasts as one confidence value or as four probabilities.
- **Options** trains on the probabilities of A–D. The [scoring guide](../CALIBRATION.md)
  shows how the loss is calculated.
- **Confidence bins** trains on the probabilities of ten possible digits,
  using whether the chosen level was correct as the target.
- **Terra reasoning** teaches the model to reproduce the teacher model's
  explanation and answer when Terra agreed with Jev.

### Does coverage affect the result?

Picking the best score on gold can favor a method with more attempts.
Restricting the comparison to checkpoints evaluated all six ways still
puts option probabilities first on all three metrics for SFT.

| Checkpoints evaluated all six ways | Lowest log loss | Highest accuracy | Lowest RPS |
|---|---|---|---|
| SFT only (29) | Option, 0.774 | Option, 68.0% | Option, 0.259 |
| SFT and RL (52) | Option, 0.774 | Sampled, 69.7% | Option, 0.259 |
