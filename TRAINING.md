# Train a headline judge

Start with **option supervised fine-tuning (SFT)**. Give the model an article
and a headline, and supply one accuracy level from 0 to 3. The model assigns
a probability to each of the four levels. You can train it without collecting
confidence scores or explanations.

[Try it on CPU](#try-it-on-cpu) · [Train on your data](#train-on-your-data) ·
[Run the benchmark](#run-the-benchmark-recipe) · [Compare reasoning objectives](#compare-reasoning-objectives) ·
[Code map](#where-to-start)

## Set up Python

Use Python 3.11 or later in a virtual environment. Name this checkout
`judge/` so the GPU launcher can find it. Check out
[HedBench](https://github.com/nullset-mit/hedbench) and
[inspect-proba](https://github.com/nullset-mit/inspect_proba) beside `judge/`.
They supply the headline rubric and the prompts. Run these commands from
`judge/`. To [redraw the figures](analysis/README.md) you can skip this setup.

```bash
python -m pip install torch transformers peft numpy scipy matplotlib pytest
python -m pip install -e ../inspect_proba -e ../hedbench
```

## Try it on CPU

This example trains on one invented pair and validates on another.
`option_b2tlog` selects the [ranked ignorance score](CALIBRATION.md#scoring-an-ordered-forecast).
The script downloads Qwen's tokenizer and configuration from Hugging Face
and builds a tiny model with random weights. Its predictions only serve
to check that the workflow runs.

```bash
demo=$(mktemp -d)
python tests/make_tiny_model.py "$demo/base"

cat > "$demo/pairs.json" <<'JSON'
{"articles": [
  {"id": "ferry", "split": "train", "article": "Ferries resume on Friday.", "headline": "Ferries return Friday"},
  {"id": "park", "split": "validation", "article": "The park will stay open.", "headline": "Park to close"}
]}
JSON
echo '{"ferry": 3, "park": 0}' > "$demo/levels.json"

python -m sft.train option_b2tlog --device cpu --base "$demo/base" \
  --pairs "$demo/pairs.json" --levels "$demo/levels.json" --out "$demo/adapter"
```

The trainer saves a LoRA adapter, a small set of weights to load alongside
the base model. Read a forecast for a new pair in the same shell.

```bash
python - "$demo/base" "$demo/adapter" <<'PY'
import sys
from pathlib import Path
from elicitation.option_readout import option_probabilities
from model.lora import load

model, tokenizer = load(sys.argv[1], "cpu", start_from=Path(sys.argv[2]))
model.eval()
pair = {"id": "bus", "article": "The bus fare stays at $2.", "headline": "Bus fares double"}
p = option_probabilities(model, tokenizer, [pair])["bus"]
print(p)
PY
```

You should see four numbers near 0.25 that sum to one, in order from
**0 (inaccurate)** to **3 (accurate)**. The function averages the
probabilities over four rotations of the answer choices.

## Train on your data

Use the two JSON formats above. Give each pair a unique ID and a split of
`train` or `validation`. Map IDs to integer levels in `levels.json`. The
trainer skips pairs without labels, so check coverage in both splits.

The command below trains Qwen3.5-2B with a rank-32 LoRA adapter. It uses
the ranked ignorance score (RIGN) to account for the order of the ratings.
Use a GPU for the full model. **Choose a fresh output directory.** The
trainer deletes the contents of `--out` at the start of a run.

```bash
python -m sft.train option_b2tlog --pairs pairs.json --levels levels.json \
  --out adapters/rign --epochs 2 --lr 5e-5 --eval-every 500 --clip 1
```

The trainer checks validation loss before training, every 500 examples and
at the end of each epoch. It saves the best adapter in `adapters/rign/` and
records each check in `adapters/rign/history.json`. To use it, run the
forecast example with `Qwen/Qwen3.5-2B` and `adapters/rign` as its two arguments.

### Choose a loss

The first argument to `sft.train` selects the training objective. The
[loss comparison](README.md#2-which-loss-should-we-train-on) uses the
same four answer probabilities for all of these.

| Objective | SFT variant | GPU job after reasoning |
|---|---|---|
| Ranked ignorance score (RIGN) | `option_b2tlog` | `METHODS=prdo_thermometer_log` |
| Ranked probability score (RPS) | `option_b2rps` | `METHODS=prdo_rps` |
| Log loss | `option_b2l` | `METHODS=prdo_log` |
| Brier score | `option_b2` | `METHODS=prdo_brier` |

### Use the MFHHD dataset

HedBench downloads the article and headline text. Run the builder for the
languages you need. It reserves 10% of the pairs for validation with seed 0.

```bash
python ../hedbench/data/download.py
python -m labels.make_mfhhd_pairs en
python -m labels.make_mfhhd_pairs other
```

| Languages | File in `labels/data/` | Train | Validation |
|---|---|---:|---:|
| English | `mfhhd_train.json` | 2,507 | 279 |
| German, French, Portuguese and Spanish | `mfhhd_other.json` | 5,115 | 568 |

Pass the generated file to `--pairs`. **Supply the levels separately.**
Use the generated IDs (for example, `mfhhd-6655`) as keys. Our runs use
levels from Jev, a model that graded each pair. The MFHHD download contains
a different annotation scheme.

## Run the benchmark recipe

The [HedBench benchmark](https://github.com/nullset-mit/hedbench/blob/main/reports/judge_training.md)
measures agreement on a single answer as well as probability quality.
Its first stage uses English option SFT with **log loss**. The second uses
**post-rationale distribution optimization (PRDO)**. The model writes four
explanations per pair, then learns from the Brier loss on the four level
probabilities after each explanation. See [how reasoning learns](CALIBRATION.md#how-reasoning-learns).

For GPU jobs, check out [vastrun](https://github.com/nullset-mit/vastrun)
beside `judge/` and follow its setup instructions for Vast.ai and SSH.
Prepare the English pairs and put your labels in
`judge/labels/data/levels.json`. Run the following commands from the
**workspace root**, one directory above `judge/`.

**These commands preview jobs.** Setting `GO=1` rents a GPU and runs the
job. Each completed job writes `runs/judge_training/<run>/job.log` and
`out/`. Run stage one before using its output in stage two.

```bash
launch=judge/jobs/judge_training/launch.sh
"$launch" PAIRS_FILE=mfhhd_train.json LEVELS_FILE=levels.json \
  BASE_METHODS= TRAIN_FIRST=m_option_b2l__log PROB_MODELS= TRAIN_SECOND= \
  EVAL_REST=m_option_b2l__log EPOCHS=4 LR=5e-5 "TRAIN_FLAGS=--eval-every 500 --clip 1"
```

Replace `SFT_RUN` with the first job's directory name. `PRIOR` supplies
the saved adapter, and `START_ADAPTER` selects it by name.

```bash
JOB=judge/jobs/rl_judge PRIOR=runs/judge_training/SFT_RUN/out \
  "$launch" LEVELS_FILE=levels.json START_ADAPTER=m_option_b2l__log \
  METHODS=prdo_brier TAG=L STEPS=400 PRDO_LR=1e-5 ANCHOR=0
```

## Compare reasoning objectives

Run this preview from `judge/` with Python alone.

```bash
python -m rl.recipes forecast_vs_correctness
```

The [example study](rl/recipes/forecast_vs_correctness.py) compares two
ways to reward an explanation. One rewards a low RPS and the other rewards
a correct top choice. A star marks each setting that differs. To design a
study, define a `RUNS` dictionary of [ReasoningRun](rl/recipes/__init__.py)
objects and use `dataclasses.replace` to vary one setting at a time.
Use [the same batches](rl/batch_plans/nonenglish_300_seed0.json) for both
runs so the training pairs and their order stay fixed.

To train this study, prepare both MFHHD files and a combined
`labels/data/screen_levels.json` with labels for both language groups.
Run the [first GPU job](#run-the-benchmark-recipe) with `m_option_b2tlog`
in both `TRAIN_FIRST` and `EVAL_REST` and `LEVELS_FILE=screen_levels.json`.
Then preview the warm-up from the workspace root, replacing `RIGN_RUN`
with that job's directory name.

```bash
launch=judge/jobs/judge_training/launch.sh
JOB=judge/jobs/rl_judge PRIOR=runs/judge_training/RIGN_RUN/out \
  "$launch" SCREEN_ARMS=prep LEVELS_FILE=screen_levels.json
```

The warm-up saves the common starting adapter, the IDs it trained on and
the difficulty of each pair. After it finishes, replace `PREP_RUN` below
with its directory name. Both runs continue from that adapter, train on
non-English pairs and validate on English pairs.

```bash
prior=$(mktemp -d)
mkdir "$prior/adapters"
cp -R runs/judge_training/PREP_RUN/out/screen_prep "$prior/adapters/"
JOB=judge/jobs/rl_judge PRIOR="$prior" "$launch" \
  SCREEN_RECIPE=forecast_vs_correctness LEVELS_FILE=screen_levels.json
```

Each run writes its settings, batches, training log and validation results
under `out/screen/<name>/`. [Compare the runs](analysis/README.md#compare-new-runs)
to see the difference on the same validation pairs.

## Where to start

| Task | Code |
|---|---|
| Build pairs and read labels | [Pair builder](labels/make_mfhhd_pairs.py) and [label readers](labels/sources.py) |
| Change a prompt or read probabilities | [Prompts](elicitation/prompts.py), [direct answer](elicitation/option_readout.py), [after reasoning](elicitation/readout.py) |
| Load or merge an adapter | [LoRA](model/lora.py) and [merge](model/merge.py) |
| Add an SFT loss | [Scoring rules](scoring/losses.py), [variant names](sft/builders.py), [training loop](sft/train.py) and [tests](tests/test_options.py) |
| Train on explanations or full replies | [PRDO](rl/prdo.py) and [GRPO](rl/grpo.py) |
| Run a reasoning study | [Study runner](rl/screen.py), [gradient updates](rl/reasoning.py) and [batch ordering](rl/curriculum.py) |
| Configure a GPU job | [SFT settings](jobs/judge_training/run.sh) and [RL settings](jobs/rl_judge/run.sh) |

To run the [tests](tests/) from `judge/` with the tiny model from the
CPU example, use `JUDGE_TINY_MODEL="$demo/base" python -m pytest -q`.
