# Fine-tune Qwen3.5-2B as a headline judge, then evaluate it on HedBench's
# 1,000 gold MFHHD pairs.
#
# Everything shares one GPU, and each model moves on as soon as what it waits
# for is there:
#
#   base      the base model, served by vLLM, writes verbalized and stated
#             replies for the variants that need them, then gets evaluated.
#   first     TRAIN_FIRST variants train (LoRA). Those whose targets are Jev's
#             labels alone start at once; the others wait for the base answers.
#   pairs     PROB_MODELS give their option probabilities on the pairs: the
#             targets of the variants trained second.
#   second    TRAIN_SECOND variants train once every PROB_MODELS' answers are in.
#   evaluate  every adapter (merged, served by vLLM) with every method, the
#             methods at once, as soon as the adapter is trained.
#
# A preflight runs all of that first on a few pairs (its logs come back in
# out/preflight), and the job stops there if anything in it fails. Whatever fails while the GPU is
# shared is tried once more with the GPU to itself.
#
# vastrun.toml stages the shared packages, SFT code and data.
#   LEVELS_FILE optional file in labels/data/ mapping pair IDs to levels 0-3
#   PAIRS_FILE  mfhhd_train.json (English, default) or mfhhd_other.json
#   LIMIT       pairs (and gold pairs) for a smoke run, which has no preflight;
#               EPOCHS (default 1)
# To resume, also ship --with prior (holding a previous run's logs/, adapters/ and
# eval/): whatever is there already is skipped.
#
# The model (one a job):
#   BASE           what is trained and evaluated (default Qwen/Qwen3.5-2B). With
#                  $SECRETS/HF_TOKEN (launch.sh: HF_TOKEN_FILE) a gated model can be fetched.
#   START_ADAPTER  an adapter in prior/adapters merged into BASE first, which then
#                  stands in for BASE: new adapters are stacked on it (s_ names)
#   BASE_NAME      name for evaluating the base model (default base)
#
# Which models do what:
#   BASE_PAIRS     pairs file (in labels/data/) the base model answers
#   BASE_METHODS   which of sampled verbalized stated_confidence option it answers with (empty skips them)
#   TRAIN_FIRST, PROB_MODELS, TRAIN_SECOND   as above
#   EVAL_REST      adapters to evaluate that are not in PROB_MODELS
#   PAIRS_METHODS  what PROB_MODELS answer the pairs with (default option; also stated_binned)
#   EVAL_METHODS   what every model is evaluated with (default all six; e.g. "option sampled")
#   LR, ANCHOR     learning rate and anchor weight (train.py --lr, --anchor-weight)
#   TRAIN_FLAGS    more train.py flags for every variant (e.g. --eval-every 500 --clip 1)
#   FLAGS_<tag>    train.py flags for variants named VARIANT__<tag> (a sweep: one
#                  variant under several names, each with its own settings)
#
# What shares the GPU (out/gpu.csv records its use every 30 s):
#   TRAIN_JOBS     trainers at once (default 4)
#   SERVERS        vLLM servers at once, at most 9 (default 2), each given
#   VLLM_MEMORY    of the GPU's memory (default 0.2)
#   PREFLIGHT      pairs per split in the preflight (default 16; 0 for none)
#
# WORK (default /workspace) holds the venv, the model cache and the merged
# models. With VENV set, that environment is used as it is and nothing is
# installed (test_judge_job.py runs the job that way, without a GPU).
set -uo pipefail
BASE=${BASE:-Qwen/Qwen3.5-2B}
BASE_NAME=${BASE_NAME:-base}
WORK=${WORK:-/workspace}
. ./labels/stage.sh || exit 1
export HF_HOME=$WORK/hf HEDBENCH_DATA=$PWD/hedbench/data/mfhhd INSPECT_LOG_LEVEL=warning
# The shipped repos sit in the job directory, which python -m puts first on sys.path:
# there hedbench/ and inspect_proba/ (no __init__.py) would import as empty namespace
# packages ahead of the editable installs. Put the real packages on the path.
# Inspect's own CLI cannot find hedbench's tasks with this set: it runs without it.
export PYTHONPATH=$PWD/hedbench:$PWD/inspect_proba/src${PYTHONPATH:+:$PYTHONPATH}
export VLLM_API_KEY=none
[ -f "${SECRETS:-}/HF_TOKEN" ] && export HF_TOKEN=$(cat "$SECRETS/HF_TOKEN")
mkdir -p out "$WORK/merged"
if [ -n "${VENV:-}" ]; then
    venv=$VENV/bin
else
    python3 -m venv --system-site-packages "$WORK/venv"
    venv=$WORK/venv/bin
    $venv/pip install -q "inspect-ai==0.3.295" -e ./inspect_proba krippendorff gdown pyyaml openai \
        "peft==0.21.2" "flash-linear-attention==0.6.1" > out/pip.log 2>&1
    $venv/pip install -q --no-deps -e ./hedbench >> out/pip.log 2>&1
fi
$venv/python -c "import torch, transformers, peft, vllm; print('torch', torch.__version__, \
'transformers', transformers.__version__, 'peft', peft.__version__, 'vllm', vllm.__version__)" \
    | tee out/environment.txt
# Once, before several trainers and servers ask for the model at the same time.
$venv/python -c "from huggingface_hub import snapshot_download; snapshot_download('$BASE')" \
    > out/download.log 2>&1 || echo "   downloading $BASE FAILED"
# Qwen3.5 is an image-text model, served here for text alone, and it thinks
# before replying unless the chat template is told otherwise.
asked=(--extra-body '{"chat_template_kwargs": {"enable_thinking": false}}')
# Stacking: START_ADAPTER (in prior/adapters) merged into BASE becomes the base that
# new adapters are trained on and served with (builders.py, the s_ names).
if [ -n "${START_ADAPTER:-}" ]; then
    start=$WORK/start_model
    if [ ! -f "$start/config.json" ]; then
        $venv/python -m model.merge "$BASE" "prior/adapters/$START_ADAPTER" "$start" \
            > out/merge_start.log 2>&1 || { echo "merging $START_ADAPTER FAILED"; tail -n 5 out/merge_start.log; exit 1; }
    fi
    BASE=$start
fi
# stated_binned is stated confidence with its value one of ten bin midpoints
# (0.05, ..., 0.95), as conftuner_b is trained to write it.
METHODS=${EVAL_METHODS:-option p_true verbalized stated_confidence sampled stated_binned}
BINNED="-T confidence_bins=10"
method_flags() {  # the -T flags that ask with METHOD
    case $1 in
        stated_binned) echo "-T method=stated_confidence $BINNED" ;;
        sampled) echo "-T method=sampled -T runs=10 -T temperature=1.0 -T smoothing=0.5" ;;
        *) echo "-T method=$1" ;;
    esac
}
# PROB_MODELS answer the pairs with each of these (option: their probabilities, the
# targets of TRAIN_SECOND; stated_binned: the replies conftuner_b starts from).
PAIRS_METHODS=${PAIRS_METHODS:-option}
pairs_dir() { [ $2 = option ] && echo "$LOGS/$1_on_pairs" || echo "$LOGS/$1_$2_on_pairs"; }
declare -A BASE_DIR=([sampled]=base_sampled [verbalized]=base_verbalized [stated_confidence]=base_stated
                     [option]=base_option [stated_binned]=base_stated_binned)
BASE_METHODS=${BASE_METHODS-verbalized stated_confidence}
TRAIN_FIRST=${TRAIN_FIRST-option_b2 p_true_b2 conftuner}
PROB_MODELS=${PROB_MODELS-option_b2}
TRAIN_SECOND=${TRAIN_SECOND-text_b2}
EVAL_REST=${EVAL_REST-p_true_b2 conftuner text_b2}

# Pools, marks, the GPU log and vLLM starts: vastrun's box helpers, shipped
# beside this script by vastrun-launch.
. ./vastrun_lib.sh
say() { vr_say "$TAG$*"; }
vr_gpu_log out/gpu.csv

# Two pools bound what shares the GPU. A server's slot is also the last digit
# of its port.
vr_pool train $(seq "${TRAIN_JOBS:-4}")
vr_pool serve $(seq "${SERVERS:-2}")

# Each piece of work leaves NAME.ok or NAME.failed in $STATE; what depends on
# it waits for one of the two.
await() { vr_await "$STATE" "$@"; }   # wait for each NAME; fails if one of them failed
listed() { vr_listed "$@"; }          # listed NAME LIST: is NAME one of the words of LIST?

# Variants whose targets are Jev's labels alone (builders.py): they do not wait
# for the base model's answers. Anything not named here waits, which is safe.
needs_base() {
    case $1 in *option_b2*|*p_true_b2*|*text_terra*) return 1 ;; esac
    return 0
}

take_server() { vr_take serve; slot=$VR_SLOT; port=$((8000 + slot)); }
free_server() { vr_give serve "$slot"; }

# JSON replies without free whitespace: with it allowed, Qwen3.5-2B can fill a
# reply with spaces where a quoted level should be (a quarter of the smoke
# run's stated answers were unreadable that way).
serve() {  # serve MODEL as NAME on the server slot taken; fails if vLLM dies first
    vr_serve "$1" "$2" $port "${VLLM_MEMORY:-0.2}" "$ROOT/vllm_$2.log" --max-model-len 8192 \
        --language-model-only --structured-outputs-config '{"backend": "xgrammar", "disable_any_whitespace": true}'
}

stop() { vr_stop; }

ask() {  # ask NAME about PAIRS with METHOD into DIR (extra -T flags after)
    local name=$1 pairs=$2 method=$3 dir=$4; shift 4
    VLLM_BASE_URL=http://localhost:$port/v1 env -u PYTHONPATH $venv/inspect eval hedbench/rubric_questions \
        --model "openai-api/vllm/$name" -T articles="$pairs" -T groups=reliability \
        $(method_flags "$method") "$@" ${LIMIT:+--limit $LIMIT} \
        "${asked[@]}" --max-connections 128 --display none --log-dir "$dir" \
        > "$dir.out" 2>&1 && return 0
    echo "   $TAG$name $method on pairs FAILED"; tail -n 5 "$dir.out"
    rm -rf "$dir"
    return 1
}

has_eval() { ls "$1"/*.eval > /dev/null 2>&1; }
evaluated() {  # NAME has a log for every method
    local method
    for method in $METHODS; do has_eval "$EVAL/$1/$method" || return 1; done
}
trained() { [ -f "$ADAPTERS/$1/adapter_config.json" ]; }

evaluate() {  # every method not yet done on the gold pairs, all at once
    local name=$1 method todo="" bad=0
    local -A pid
    mkdir -p "$EVAL/$name"
    for method in $METHODS; do has_eval "$EVAL/$name/$method" || todo="$todo $method"; done
    for method in $todo; do
        rm -rf "$EVAL/$name/$method"
        VLLM_BASE_URL=http://localhost:$port/v1 env -u PYTHONPATH $venv/inspect eval hedbench/headline_accuracy \
            --model "openai-api/vllm/$name" $(method_flags $method) \
            ${GOLD_LIMIT:+-T limit=$GOLD_LIMIT} "${asked[@]}" \
            --max-connections 128 --display none --log-dir "$EVAL/$name/$method" \
            > "$EVAL/$name/$method.out" 2>&1 &
        pid[$method]=$!
    done
    for method in $todo; do
        wait ${pid[$method]} && continue
        echo "   $TAG$name $method FAILED"; tail -n 5 "$EVAL/$name/$method.out"
        rm -rf "$EVAL/$name/$method"
        bad=1
    done
    [ $bad = 0 ] && say "   evaluated $name"
    return $bad
}

train() {
    trained "$1" && { say "train $1: already done"; return 0; }
    local taken bad=0
    vr_take train; taken=$VR_SLOT
    say "train $1"
    # A sweep's name, VARIANT__TAG, takes FLAGS_TAG's train.py flags on top of TRAIN_FLAGS.
    local flags=""
    case $1 in *__*) local named=FLAGS_${1##*__}; flags=${!named:-} ;; esac
    (OMP_NUM_THREADS=4 $venv/python -m sft.train "$1" --base "$BASE" \
        --pairs "$PAIRS" --logs "$LOGS" --out "$ADAPTERS/$1" --epochs "${EPOCHS:-1}" --lr "${LR:-1e-4}" \
        --anchor-weight "${ANCHOR:-0.5}" ${LIMIT:+--limit $LIMIT} ${TRAIN_FLAGS:-} $flags \
        > "$ADAPTERS/$1.log" 2>&1) || bad=1
    vr_give train "$taken"
    if [ $bad = 0 ]; then
        say "   trained $1 $(tail -n 1 "$ADAPTERS/$1.log")"
    else
        echo "   ${TAG}train $1 FAILED"; tail -n 20 "$ADAPTERS/$1.log"
        rm -rf "$ADAPTERS/$1"   # a checkpoint saved before the failure is not the adapter
    fi
    return $bad
}

base_answers() {  # the base model's answers on the pairs, then its evaluation
    local method todo="" bad=0
    local -A pid
    for method in $BASE_METHODS; do
        [ -f "$LOGS/${BASE_DIR[$method]}.done" ] || todo="$todo $method"
    done
    if [ -z "$todo" ] && evaluated $BASE_NAME; then
        touch "$STATE/base.ok"
        say "base model: already done"
        return 0
    fi
    take_server
    say "base model on the pairs:${todo:- already done}"
    serve $BASE $BASE_NAME || { free_server; return 1; }
    for method in $todo; do
        ask $BASE_NAME "$BASE_ASKED" $method "$LOGS/${BASE_DIR[$method]}" &
        pid[$method]=$!
    done
    for method in $todo; do
        if wait ${pid[$method]}; then touch "$LOGS/${BASE_DIR[$method]}.done"; else bad=1; fi
    done
    # The trainers waiting for these answers go on while the evaluation runs.
    if [ $bad = 0 ]; then touch "$STATE/base.ok"; say "   base answers done"; else touch "$STATE/base.failed"; fi
    evaluated $BASE_NAME || evaluate $BASE_NAME || bad=1
    stop; free_server
    return $bad
}

adapter() {  # one adapter: wait for what its targets need, train, answer the pairs, evaluate
    local variant=$1 model method needed=base pairs=0 gold=0 bad=0
    if listed $variant "$TRAIN_FIRST"; then
        if needs_base $variant && ! await base; then
            echo "   ${TAG}train $variant FAILED: no base answers"; return 1
        fi
        train $variant || return 1
    elif listed $variant "$TRAIN_SECOND"; then
        for model in $PROB_MODELS; do [ $model = $variant ] || needed="$needed $model.pairs"; done
        if ! await $needed; then
            echo "   ${TAG}train $variant FAILED: its targets are missing"; return 1
        fi
        train $variant || return 1
    fi
    if listed $variant "$PROB_MODELS"; then
        for method in $PAIRS_METHODS; do [ -d "$(pairs_dir $variant $method)" ] || pairs=1; done
    fi
    listed $variant "$PROB_MODELS $EVAL_REST" && ! evaluated $variant && gold=1
    if [ $pairs = 0 ]; then
        listed $variant "$PROB_MODELS" && touch "$STATE/$variant.pairs.ok"
        [ $gold = 0 ] && return 0
    fi
    trained $variant || { echo "   ${TAG}no adapter for $variant"; return 1; }
    # The slot first: a merged model is 4 GB of disk and the merge uses the GPU.
    take_server
    if ! $venv/python -m model.merge $BASE "$ADAPTERS/$variant" "$MERGED/$variant" \
            > "$ROOT/merge_$variant.log" 2>&1; then
        echo "   ${TAG}merge $variant FAILED"; tail -n 5 "$ROOT/merge_$variant.log"
        free_server; return 1
    fi
    if serve "$MERGED/$variant" "$variant"; then
        if [ $pairs = 1 ]; then
            local missing=0 dir
            for method in $PAIRS_METHODS; do
                dir=$(pairs_dir $variant $method)
                [ -d "$dir" ] || ask $variant "$PAIRS" $method "$dir" || missing=1
            done
            if [ $missing = 0 ]; then touch "$STATE/$variant.pairs.ok"; else bad=1; fi
        fi
        [ $gold = 1 ] && { evaluate $variant || bad=1; }
        stop
    else
        bad=1
    fi
    rm -rf "$MERGED/$variant"
    free_server
    return $bad
}

finished() {  # run NAME's work and record how it ended
    local name=$1; shift
    if "$@"; then
        touch "$STATE/$name.ok"
    else
        touch "$STATE/$name.failed"
        listed $name "$PROB_MODELS" && [ ! -f "$STATE/$name.pairs.ok" ] && touch "$STATE/$name.pairs.failed"
    fi
}

failures() { (cd "$STATE" && ls *.failed) | sed 's/\.failed$//' | grep -v '\.pairs$' | tr '\n' ' '; }

everything() {  # everything at once ("shared"), or one at a time in the order of what waits on what
    local variant order="" started=""
    rm -rf "$STATE"; mkdir -p "$STATE"
    for variant in $TRAIN_FIRST $PROB_MODELS $EVAL_REST; do
        listed $variant "$TRAIN_SECOND" || listed $variant "$order" || order="$order $variant"
    done
    for variant in $TRAIN_SECOND; do listed $variant "$order" || order="$order $variant"; done
    if [ "$1" = shared ]; then
        finished base base_answers & started=$!
        for variant in $order; do finished $variant adapter $variant & started="$started $!"; done
        wait $started
    else
        finished base base_answers
        for variant in $order; do finished $variant adapter $variant; done
    fi
    ! ls "$STATE"/*.failed > /dev/null 2>&1
}

pipeline() {  # pipeline ROOT: the whole job with its results under ROOT; fails if any of it failed
    ROOT=$1; LOGS=$ROOT/logs; ADAPTERS=$ROOT/adapters; EVAL=$ROOT/eval; STATE=$ROOT/state
    MERGED=$WORK/merged/$(basename "$ROOT")
    mkdir -p "$LOGS" "$ADAPTERS" "$EVAL" "$MERGED"
    stage_training_logs "$LOGS" || return 1
    cp -n labels/logs/terra_answers.json "$LOGS/" 2> /dev/null   # text_terra's targets
    # Each part on its own: a prior without adapters/ still has its logs and evaluations.
    local part
    for part in adapters:$ADAPTERS eval:$EVAL; do
        [ -d "prior/${part%%:*}" ] && cp -rn "prior/${part%%:*}/." "${part#*:}/"
    done
    everything shared && return 0
    say "retrying what failed, one at a time: $(failures)"
    everything alone
}

BASE_ASKED=$PAIRS_DIR/${BASE_PAIRS:-$PAIRS_FILE}
GOLD_LIMIT=${LIMIT:-}

if [ -n "$BASE_METHODS$PROB_MODELS" ]; then
    $venv/python -c 'import inspect
from hedbench.rubric_questions import rubric_questions
if "articles" not in inspect.signature(rubric_questions).parameters:
    raise SystemExit("HedBench lacks the articles argument. Refusing to substitute gold pairs for training pairs.")' || exit 1
fi

TAG=""
if [ "${PREFLIGHT:-16}" != 0 ] && [ -z "${LIMIT:-}" ]; then
    # The same job on a few pairs of each split, so that a variant that cannot
    # run fails in the first minutes and not after an hour; it also loads the
    # model and compiles the kernels the full run then finds ready. It works
    # outside out/, so that its adapters are never copied back.
    preflight=$WORK/preflight
    small=$preflight/pairs.json
    mkdir -p "$preflight"
    $venv/python - "$PAIRS" "$small" "${PREFLIGHT:-16}" <<'EOF'
import json, sys
source, small, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
data = json.load(open(source))
data["articles"] = [row for split in ("train", "validation")
                    for row in [r for r in data["articles"] if r["split"] == split][:n]]
json.dump(data, open(small, "w"))
EOF
    full_pairs=$PAIRS; full_asked=$BASE_ASKED
    TAG="preflight: " PAIRS=$small BASE_ASKED=$small GOLD_LIMIT=8
    say "start"
    pipeline "$preflight"; passed=$?
    find "$preflight" -name '*.safetensors' -delete
    cp -r "$preflight" out/
    if [ $passed != 0 ]; then
        say "FAILED: $(failures)- the full run was not started"
        exit 1
    fi
    say "passed"
    TAG="" PAIRS=$full_pairs BASE_ASKED=$full_asked GOLD_LIMIT=""
fi

if pipeline "$PWD/out"; then
    say done
else
    say "done, with failures: $(failures)"
    exit 1
fi
