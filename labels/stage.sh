# Both GPU jobs select one dataset and use its labels for the whole run.
PAIRS_FILE=${PAIRS_FILE:-mfhhd_train.json}
PAIRS_DIR=$PWD/labels/data
PAIRS=$PAIRS_DIR/$PAIRS_FILE

stage_training_logs() {
    local logs=$1 item
    # Resume saved replies and answer-only labels. Historical Jev directories
    # can contain several datasets, so always get Inspect logs from this split.
    for item in prior/logs/*; do
        [ -e "$item" ] && [ "$item" != prior/logs/jev ] || continue
        cp -rn "$item" "$logs/" || return 1
    done
    if [ -n "${LEVELS_FILE:-}" ]; then
        cp "$PAIRS_DIR/$LEVELS_FILE" "$logs/levels.json" || return 1
    elif [ ! -f "$logs/levels.json" ]; then
        mkdir -p "$logs/jev" || return 1
        cp "labels/logs/jev_${PAIRS_FILE%.json}"/*.eval "$logs/jev/" || return 1
    fi
}
