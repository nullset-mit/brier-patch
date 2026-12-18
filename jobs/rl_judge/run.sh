# Sample rationales or full replies and evaluate on HedBench's gold pairs.
# vastrun.toml stages the shared packages, RL code and data.
# Use JOB=judge/jobs/rl_judge with judge/jobs/judge_training/launch.sh.
#   LEVELS_FILE optional file in labels/data/ mapping pair IDs to levels 0-3
#   PILOT_ARMS   run the RPS comparison in pilot.py instead of METHODS.
#   SCREEN_ARMS  rl/screen.py instead of METHODS: "prep", then a list of arms (see below)
#   SCREEN_RECIPE  rl/screen.py with a study module's RUNS (rl/recipes), e.g. forecast_vs_correctness
#   PAIR_FEATURES=1  rl/pair_features.py: per-pair readouts and SAMPLES (10) rationales
#   CROSS="NAME=DIR ..."  rl/cross_readout.py: each adapter (prior/adapters/DIR) writes DRAWS (8)
#                rationales per English validation pair, and each reads all of them
#                PILOT_START names the unmerged prior adapter, OFFSET skips batches.
#   METHODS        any of rlvr rlcr doubt verbal prdo_log prdo_brier prdo_rps prdo_thermometer_log rlcd
#                  (default rlvr rlcr doubt verbal), run in the supplied order
#   EVAL_METHODS   inspect-proba methods on gold (default all six, empty skips this sweep)
#   EVAL_RATIONALES  post-rationale draws per gold pair (default 4, 0 skips this evaluation)
#   PRDO_STEPS (400), PRDO_LR (1e-5), ANCHOR (0)   prdo.py's steps, LR and token-anchor weight
#   rlcd           openjev-rlcd's stage 2 (prdo.py --score-function): the rationales rewarded by
#                  their own readout's proper score; SF_COEF (0.3), KL_BETA (0.04), RLCD_RULE (brier)
#   READ_START=1   also read out the start model itself the PRDO way
#   READ_FORMATS   the start model's readout prompts (default rlvr; argue: a case for each
#                  level, then decide; its readouts are named ..._argue, 1,000 tokens allowed)
#   START_ADAPTER  an adapter in prior/adapters merged into Qwen3.5-2B first (or several
#                  joined by "+", merged in order): the
#                  model RL starts from, a new LoRA adapter trained on top (else
#                  the untrained model)
#   ROLLOUTS       vllm (default: a vLLM server holding the start model samples,
#                  handed the adapter every step) or hf
#   KL             weight of the per-token KL to the start model (default 0.05)
#   FROZEN, BINS   Rewarding Doubt's frozen answers (a log directory in prior/logs,
#                  default base_stated) and confidence bins (default none)
#   STEPS (default 150), LOSS (dapo or cispo), LR (default 1e-5)
#   PAIRS_FILE  mfhhd_train.json (English, default) or mfhhd_other.json
#   PREFLIGHT_STEPS  steps of every method before the real runs (default 2; 0 for none)
#   STEPS 0        one full pass over the training pairs (grpo.py --steps 0)
#   TAG            added to the run's name as __TAG (a sweep: several boxes, one method)
#   REWARD_RULE    RLCR's scoring rule for the confidence: brier (default) or log
#   STRATIFY=1     interleave the levels within each pass, preserving class frequencies
#   CURRICULUM=1   one pass easy to hard by the start model's surprise at Jev's level
#   CURRICULUM_ORDER  phased (default: curriculum.py's three phases, level mix kept) or
#                  sorted (strictly by increasing surprise)
#   LIMIT          gold pairs evaluated (a smoke run)
set -uo pipefail
QWEN=Qwen/Qwen3.5-2B
. ./labels/stage.sh || exit 1
LOGS=$PWD/out/logs; EVAL=$PWD/out/eval
METHODS=${METHODS-rlvr rlcr doubt verbal}
EVAL_METHODS=${EVAL_METHODS-option p_true verbalized stated_confidence sampled stated_binned}
EVAL_RATIONALES=${EVAL_RATIONALES:-4}
[[ $EVAL_RATIONALES =~ ^(0|[1-9][0-9]*)$ ]] || { echo "EVAL_RATIONALES must be a nonnegative integer"; exit 1; }
export HF_HOME=/workspace/hf HEDBENCH_DATA=$PWD/hedbench/data/mfhhd INSPECT_LOG_LEVEL=warning
export VLLM_API_KEY=none VLLM_ALLOW_RUNTIME_LORA_UPDATING=True
# As in judge_training/run.sh: the repos in the job directory would otherwise import
# as empty namespace packages ahead of the editable installs.
# Inspect's own CLI cannot find hedbench's tasks with this set: it runs without it.
export PYTHONPATH=$PWD/hedbench:$PWD/inspect_proba/src${PYTHONPATH:+:$PYTHONPATH}
mkdir -p out "$LOGS" "$EVAL" /workspace/merged
stage_training_logs "$LOGS" || exit 1
python3 -m venv --system-site-packages /workspace/venv
venv=/workspace/venv/bin
$venv/pip install -q "inspect-ai==0.3.295" -e ./inspect_proba krippendorff gdown pyyaml openai \
    "peft==0.21.2" "flash-linear-attention==0.6.1" > out/pip.log 2>&1
$venv/pip install -q --no-deps -e ./hedbench >> out/pip.log 2>&1
thinking_off='{"chat_template_kwargs": {"enable_thinking": false}}'
# The GPU log and vLLM starts: vastrun's box helpers, shipped beside this script.
. ./vastrun_lib.sh
say() { vr_say "$@"; }
vr_gpu_log out/gpu.csv

BASE=$QWEN
if [ -n "${START_ADAPTER:-}" ]; then
    BASE=/workspace/start_model
    # START_ADAPTER may be several adapters joined by "+", merged in that order (an adapter
    # stacked on another: m_option_b2l__log+s_text_terra__L).
    merged_so_far=$QWEN; n=0
    for adapter in ${START_ADAPTER//+/ }; do
        n=$((n + 1)); into=/workspace/start_model_$n
        say "merge $adapter into the start"
        $venv/python -m model.merge "$merged_so_far" "prior/adapters/$adapter" "$into" >> out/merge_start.log 2>&1 \
            || { echo "   merge FAILED"; tail -n 5 out/merge_start.log; exit 1; }
        merged_so_far=$into
    done
    BASE=$merged_so_far
fi

serve() {  # serve MODEL as NAME on port 8000 with this share of the GPU (extra flags after)
    local model=$1 name=$2 share=$3
    shift 3
    vr_serve "$model" "$name" 8000 "$share" "out/vllm_$name.log" --max-model-len 8192 \
        --language-model-only "$@" \
        --structured-outputs-config '{"backend": "xgrammar", "disable_any_whitespace": true}'
}
stop() { vr_stop; }

if [ -n "${PILOT_ARMS:-}" ]; then
    [ "$BASE" = "$QWEN" ] || { echo "Use PILOT_START without START_ADAPTER"; exit 1; }
    prior="$PWD/prior/adapters/${PILOT_START:-prdo_rps100}"
    [ -f "$prior/adapter_config.json" ] || { echo "Missing pilot checkpoint"; exit 1; }
    say "RPS pilot: $PILOT_ARMS"
    serve "$BASE" start 0.3 --enable-lora --max-lora-rank 32 --max-loras 2 || exit 1
    status=0
    "$venv/python" -u -m rl.pilot $PILOT_ARMS --start "$prior" --base "$BASE" \
        --pairs "$PAIRS" --logs "$LOGS" --terra labels/logs/terra_answers.json \
        --out "$PWD/out/pilot" --steps "${STEPS:-100}" --offset "${OFFSET:-100}" \
        --lr "${PRDO_LR:-1e-5}" --eval-draws "${EVAL_DRAWS:-2}" || status=$?
    stop
    exit "$status"
fi

if [ -n "${PAIR_FEATURES:-}" ]; then
    # rl/pair_features.py: option readouts of the SFT start and the warm-up start on every
    # labelled English and non-English pair, and SAMPLES rationales from the warm-up start.
    say "pair features"
    serve "$BASE" start 0.3 --enable-lora --max-lora-rank 32 --max-loras 2 || exit 1
    status=0
    # FEATURE_ADAPTERS (sft warm): which of the two; FRACTION (1): a random share of the pairs.
    adapters=()
    for name in ${FEATURE_ADAPTERS:-sft warm}; do
        case $name in
            sft)  adapters+=(--adapter "sft=$PWD/prior/adapters/${SCREEN_START:-m_option_b2tlog}") ;;
            warm) adapters+=(--adapter "warm=$PWD/prior/adapters/screen_prep/adapter") ;;
        esac
    done
    "$venv/python" -u -m rl.pair_features --base "$BASE" --levels "$LOGS/levels.json" \
        --pairs labels/data/mfhhd_train.json labels/data/mfhhd_other.json "${adapters[@]}" --draws warm \
        --samples "${SAMPLES:-10}" --fraction "${FRACTION:-1}" ${LIMIT:+--limit $LIMIT} \
        --out "$PWD/out/pair_features" || status=$?
    stop
    exit "$status"
fi

if [ -n "${CROSS:-}" ]; then
    say "cross readout: $CROSS"
    spec=()
    for item in $CROSS; do
        dir="$PWD/prior/adapters/${item#*=}"
        [ -f "$dir/adapter_config.json" ] || { echo "Missing adapter $dir"; exit 1; }
        spec+=(--rationale "${item%%=*}=$dir" --readout "${item%%=*}=$dir")
    done
    serve "$BASE" start 0.3 --enable-lora --max-lora-rank 32 --max-loras 2 || exit 1
    status=0
    "$venv/python" -u -m rl.cross_readout --base "$BASE" --levels "$LOGS/levels.json" \
        --valid-pairs labels/data/mfhhd_train.json "${spec[@]}" --draws "${DRAWS:-8}" \
        ${LIMIT:+--limit $LIMIT} --out "$PWD/out/cross_readout" || status=$?
    stop
    exit "$status"
fi

if [ -n "${SCREEN_ARMS:-}${SCREEN_RECIPE:-}" ]; then
    # rl/screen.py: SCREEN_ARMS=prep (from prior/adapters/$SCREEN_START, default
    # m_option_b2tlog), earlier arm names, or SCREEN_RECIPE=a study module in rl/recipes
    # (its RUNS hold every setting; ORDER, STEPS, SEED, EVAL_DRAWS, PRDO_LR apply to arm
    # names only). Runs continue prior/adapters/screen_prep (prep's output), train on the
    # non-English pairs and validate on the English ones; LEVELS_FILE holds both.
    # Python resolves the optional inputs below (the entropy order's SFT start, the spread
    # order's spreads, Terra's rationales) and stops before training if a run lacks one.
    [ "$BASE" = "$QWEN" ] || { echo "Use SCREEN_START without START_ADAPTER"; exit 1; }
    if [ "${SCREEN_ARMS:-}" = prep ]; then
        start="$PWD/prior/adapters/${SCREEN_START:-m_option_b2tlog}"; extra=(prep --out "$PWD/out/screen_prep")
    else
        start="$PWD/prior/adapters/screen_prep/adapter"
        if [ -n "${SCREEN_RECIPE:-}" ]; then
            extra=(--recipe "$SCREEN_RECIPE" --out "$PWD/out/screen")
        else   # ORDER=shuffle: the same pairs in a random order (out/screen_shuffle)
            extra=($SCREEN_ARMS --order "${ORDER:-curriculum}" --out "$PWD/out/screen${ORDER:+_$ORDER}")
        fi
        extra+=(--prep "$PWD/prior/adapters/screen_prep"
                --entropy-start "$PWD/prior/adapters/${SCREEN_START:-m_option_b2tlog}"
                --spread "$PWD/prior/adapters/screen_prep/spread.json"
                --terra labels/logs/terra_answers_other.json)
    fi
    [ -f "$start/adapter_config.json" ] || { echo "Missing screen start $start"; exit 1; }
    say "screen: ${SCREEN_RECIPE:-$SCREEN_ARMS}"
    serve "$BASE" start 0.3 --enable-lora --max-lora-rank 32 --max-loras 2 || exit 1
    status=0
    "$venv/python" -u -m rl.screen "${extra[@]}" --start "$start" --base "$BASE" \
        --train-pairs labels/data/mfhhd_other.json --valid-pairs labels/data/mfhhd_train.json \
        --levels "$LOGS/levels.json" --steps "${STEPS:-50}" --warmup "${WARMUP:-25}" \
        --lr "${PRDO_LR:-1e-5}" --eval-draws "${EVAL_DRAWS:-2}" --seed "${SEED:-0}" || status=$?
    stop
    exit "$status"
fi

train() {  # train METHOD for STEPS into OUT
    local method=$1 steps=$2 out=$3 bad=0
    if [ "${ROLLOUTS:-vllm}" = vllm ]; then
        serve $BASE start 0.3 --enable-lora --max-lora-rank 32 --max-loras 2 || return 1
    fi
    local stratify=""
    [ "${STRATIFY:-0}" = 1 ] && stratify=--stratify
    case $method in
        prdo_*)   # PRDO (prdo.py): the rule is in the name; STEPS 0 means PRDO_STEPS
            [ "$steps" = 0 ] && steps=${PRDO_STEPS:-400}
            ($venv/python -m rl.prdo --pairs "$PAIRS" --logs "$LOGS" --base "$BASE" \
                --out "$out" $stratify --steps "$steps" --rule "${method#prdo_}" --anchor "${ANCHOR:-0}" \
                --lr "${PRDO_LR:-1e-5}" --rollouts "${ROLLOUTS:-vllm}" > "$out.log" 2>&1) || bad=1 ;;
        rlcd)     # RLCD stage 2: PRDO's loop with the score-function term; STEPS 0 means PRDO_STEPS
            [ "$steps" = 0 ] && steps=${PRDO_STEPS:-400}
            ($venv/python -m rl.prdo --pairs "$PAIRS" --logs "$LOGS" --base "$BASE" \
                --out "$out" $stratify --steps "$steps" --rule "${RLCD_RULE:-brier}" --score-function "${SF_COEF:-0.3}" \
                --kl-beta "${KL_BETA:-0.04}" --lr "${PRDO_LR:-1e-5}" --rollouts "${ROLLOUTS:-vllm}" \
                > "$out.log" 2>&1) || bad=1 ;;
        *)
            ($venv/python -m rl.grpo "$method" --pairs "$PAIRS" --logs "$LOGS" --base "$BASE" \
                --out "$out" $stratify --steps "$steps" --loss "${LOSS:-dapo}" --lr "${LR:-1e-5}" --kl "${KL:-0.05}" \
                --rollouts "${ROLLOUTS:-vllm}" --frozen "${FROZEN:-base_stated}" ${BINS:+--bins $BINS} \
                --reward-rule "${REWARD_RULE:-brier}" ${CURRICULUM:+--curriculum "$LOGS/curriculum.json" --curriculum-order "${CURRICULUM_ORDER:-phased}"} \
                > "$out.log" 2>&1) || bad=1 ;;
    esac
    [ "${ROLLOUTS:-vllm}" = vllm ] && stop
    [ $bad = 0 ] || { echo "   train $method FAILED"; tail -n 20 "$out.log"; }
    return $bad
}

evaluate() {  # merge NAME's adapter into the start and read it out with every method
    local name=$1 method extra bad=0 pids=""
    [ -n "$EVAL_METHODS" ] || return 0
    mkdir -p "$EVAL/$name"
    $venv/python -m model.merge $BASE "out/$name/adapter" "/workspace/merged/$name" > "out/merge_$name.log" 2>&1 \
        || { echo "   merge $name FAILED"; tail -n 5 "out/merge_$name.log"; return 1; }
    serve "/workspace/merged/$name" "$name" 0.85 || return 1
    for method in $EVAL_METHODS; do
        case $method in
            sampled) extra="-T method=sampled -T runs=10 -T temperature=1.0 -T smoothing=0.5" ;;
            stated_binned) extra="-T method=stated_confidence -T confidence_bins=10" ;;
            *) extra="-T method=$method" ;;
        esac
        VLLM_BASE_URL=http://localhost:8000/v1 env -u PYTHONPATH $venv/inspect eval hedbench/headline_accuracy \
            --model "openai-api/vllm/$name" $extra ${LIMIT:+-T limit=$LIMIT} --extra-body "$thinking_off" \
            --max-connections 128 --display none --log-dir "$EVAL/$name/$method" \
            > "$EVAL/$name/$method.out" 2>&1 &
        pids="$pids $!"
    done
    for pid in $pids; do wait "$pid" || bad=1; done
    stop
    rm -rf "/workspace/merged/$name"
    if [ $bad = 0 ]; then say "   evaluated $name"; else echo "   evaluate $name: a method FAILED"; fi
    return $bad
}

post_rationale() {  # post_rationale NAME [ADAPTER [FORMAT]]: PRDO's readout (the level distribution
                   # after a sampled rationale) on the gold pairs, from the start model with ADAPTER
    local name=$1 adapter=${2:-} form=${3:-rlvr} bad=0 max_new=400
    [ "$EVAL_RATIONALES" != 0 ] || return 0
    [ "$form" = argue ] && max_new=1000
    serve $BASE start 0.3 --enable-lora --max-lora-rank 32 --max-loras 2 || return 1
    ($venv/python -m rl.prdo --evaluate "$name" --base "$BASE" ${adapter:+--adapter "$adapter"} \
        --format "$form" --max-new $max_new --eval-rationales "$EVAL_RATIONALES" \
        --out "$EVAL" --rollouts vllm ${LIMIT:+--limit $LIMIT} > "$EVAL/post_rationale_$name.log" 2>&1) || bad=1
    stop
    [ $bad = 0 ] && say "   post-rationale readout of $name: $(tail -n 1 "$EVAL/post_rationale_$name.log")" \
        || { echo "   post-rationale readout of $name FAILED"; tail -n 10 "$EVAL/post_rationale_$name.log"; }
    return $bad
}

# The curriculum's difficulties: the start model's option probabilities on the
# training pairs, scored against Jev's levels (rl/curriculum.py).
if [ -n "${CURRICULUM:-}" ] && [ ! -f "$LOGS/curriculum.json" ]; then
    $venv/python -c 'import inspect
from hedbench.rubric_questions import rubric_questions
if "articles" not in inspect.signature(rubric_questions).parameters:
    raise SystemExit("HedBench lacks the articles argument. Refusing to substitute gold pairs for training pairs.")' || exit 1
    say "curriculum: the start model's option probabilities on the pairs"
    serve $BASE start 0.85 || exit 1
    VLLM_BASE_URL=http://localhost:8000/v1 env -u PYTHONPATH $venv/inspect eval hedbench/rubric_questions \
        --model openai-api/vllm/start -T articles="$PAIRS" -T groups=reliability -T method=option \
        --extra-body "$thinking_off" --max-connections 128 --display none \
        --log-dir "$LOGS/start_option" > "$LOGS/start_option.out" 2>&1 \
        || { echo "   option probabilities FAILED"; tail -n 5 "$LOGS/start_option.out"; exit 1; }
    stop
    labels=$LOGS/jev
    [ -f "$LOGS/levels.json" ] && labels=$LOGS/levels.json
    ($venv/python -m rl.curriculum "$LOGS/start_option" "$labels" "$LOGS/curriculum.json") \
        || { echo "   curriculum FAILED"; exit 1; }
fi

if [ "${PREFLIGHT_STEPS:-2}" != 0 ]; then
    for method in $METHODS; do
        say "preflight: $method"
        train $method "${PREFLIGHT_STEPS:-2}" "$PWD/out/preflight_$method" \
            || { say "preflight FAILED: the real runs were not started"; exit 1; }
        tail -n 1 "out/preflight_$method.log"
    done
    rm -rf out/preflight_*/adapter out/preflight_*/rollout_adapters out/preflight_*/checkpoints
fi

failed=""
if [ -n "${READ_START:-}" ]; then   # the start model's own post-rationale readouts, once a format
    for form in ${READ_FORMATS:-rlvr}; do
        suffix=; [ "$form" = rlvr ] || suffix=_$form
        name=${START_ADAPTER:+s_}start_readout$suffix${TAG:+__$TAG}
        post_rationale $name "" $form || failed="$failed $name"
    done
fi
for method in $METHODS; do
    name=${START_ADAPTER:+s_}rl_$method${TAG:+__$TAG}
    say "train $name"
    if train $method "${STEPS:-150}" "$PWD/out/$name"; then
        tail -n 1 "out/$name.log"
        rm -rf "out/$name/rollout_adapters"
        say "evaluate $name"
        evaluate $name || failed="$failed $name"
        post_rationale $name "$PWD/out/$name/adapter" || failed="$failed $name/post_rationale"
    else
        failed="$failed $name"
    fi
done
say "done${failed:+, with failures:$failed}"
[ -z "$failed" ]
