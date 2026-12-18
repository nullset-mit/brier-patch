#!/usr/bin/env bash
# Launch judge/jobs/judge_training (or JOB=judge/jobs/rl_judge) on one Vast box with
# vastrun-launch (the vastrun repo, in vastrun/): stage what the job ships, rent,
# run, fetch, destroy. Prints the plan and rents nothing unless GO=1.
#
#   judge/jobs/judge_training/launch.sh NAME=VALUE ...        plan only
#   GO=1 judge/jobs/judge_training/launch.sh NAME=VALUE ...   rent, run, fetch, destroy
#   GO=1 QUEUE=1 ... launch.sh NAME=VALUE ...   rent nothing: a running box of the same
#                  JOB takes it when its own job is done (vastrun-queue lists them)
#
# Each NAME=VALUE is one of the job's settings (see its run.sh), e.g.
#   PAIRS_FILE=mfhhd_train.json "TRAIN_FIRST=option_b2 p_true_b2" PROB_MODELS= \
#   TRAIN_SECOND= "EVAL_REST=option_b2 p_true_b2" LR=5e-5
#
# The launcher's own settings come from the environment:
#   JOB        judge/jobs/judge_training (default), judge/jobs/rl_judge
#              or writer_rl/job: which vastrun.toml
#   PRIOR      a previous run's out/ to resume from (its logs/, adapters/, eval/)
#   MAX_HOURS  (default 3)    RACE  boxes rented at once (default 3)
#   SMALL=1    24-32 GB cards (RTX 3090, 4090, 5090) instead of 80 GB ones
#   MAX_PRICE  dollars an hour, replacing the GPU class's cap
#   HF_TOKEN_FILE  a file holding a Hugging Face token, for a gated BASE; it goes to
#              the box over ssh as a secret, never in the tarball or a log
#   JEV_KEY_FILE  the same for TypeSafe's key (writer_rl/job's reward judge, Jev)
# The driver's output also goes to runs/judge_training/driver-<time>.log.
set -euo pipefail
cd "$(dirname "$0")/../../.."   # /workspace: judge/, hedbench/, inspect_proba/, runs/
JOB=${JOB:-judge/jobs/judge_training}
# The container's home does not survive a reset; the package is reinstalled then.
command -v vastrun-launch > /dev/null || python3 -m pip install -q -e ./vastrun
flags=(--race "${RACE:-3}")
[ "${GO:-}" = 1 ] && flags+=(--go)
[ "${QUEUE:-}" = 1 ] && flags+=(--queue)
[ "${SMALL:-}" = 1 ] && flags+=(--gpus small)
[ -n "${PRIOR:-}" ] && flags+=(--prior "$PRIOR")
[ -n "${MAX_HOURS:-}" ] && flags+=(--max-hours "$MAX_HOURS")
[ -n "${MAX_PRICE:-}" ] && flags+=(--max-price "$MAX_PRICE")
[ -n "${HF_TOKEN_FILE:-}" ] && flags+=(--secret "HF_TOKEN=$HF_TOKEN_FILE")
[ -n "${JEV_KEY_FILE:-}" ] && flags+=(--secret "TYPESAFE_API_KEY=$JEV_KEY_FILE")
# exec, so that a signal sent to the launcher reaches the driver and its teardown.
exec vastrun-launch "$JOB/vastrun.toml" "${flags[@]}" "$@"
