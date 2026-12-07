#!/usr/bin/env bash
# Runs all the PBS comparison experiments on GPUs 0 and 1.
# Jobs are put in a shared queue: each GPU takes the next job
# as soon as it has finished its own (at most 2 jobs in parallel).
# Logs: logs/comparison/<name>.log; summary: logs/comparison/summary.txt

set -u
cd "$(dirname "$0")"

PY=jaxtfhe/bin/python
LOGDIR=logs/comparison
mkdir -p "$LOGDIR"

JOBS=()
for fn in sigmoid tanh; do
    JOBS+=("pbs_precis.py --degree_lut 2**11 --function $fn")
    JOBS+=("pbs_init.py   --degree_lut 2**11 --function $fn")
    JOBS+=("pbs_comp.py   --degree_lut 2**11 --function $fn")
    JOBS+=("pbs_drift.py  --degree_lut 2**11 --function $fn")
    JOBS+=("pbs_init.py   --degree_lut 2**16 --function $fn")
    JOBS+=("pbs_comp.py   --degree_lut 2**15 --function $fn")
    JOBS+=("pbs_drift.py  --degree_lut 2**15 --function $fn")
    JOBS+=("pbs_collapse.py --degree_lut 2**11 --collapse 3 --function $fn")
    JOBS+=("pbs_collapse.py --degree_lut 2**15 --collapse 3 --function $fn")
    JOBS+=("pbs_ebs.py    --degree_lut 2**11 --nu 5 --function $fn")
    JOBS+=("pbs_ebs.py    --degree_lut 2**12 --nu 4 --function $fn")
    JOBS+=("pbs_ebs.py    --degree_lut 2**13 --nu 3 --function $fn")
    JOBS+=("pbs_ebs.py    --degree_lut 2**14 --nu 2 --function $fn")
    JOBS+=("pbs_ebs.py    --degree_lut 2**15 --nu 1 --function $fn")
done

# Shared counter (protected by flock) to distribute the jobs.
COUNTER="$LOGDIR/.counter"
LOCK="$LOGDIR/.lock"
SUMMARY="$LOGDIR/summary.txt"
echo 0 > "$COUNTER"
: > "$SUMMARY"

next_job() {
    (
        flock 9
        i=$(cat "$COUNTER")
        echo $((i + 1)) > "$COUNTER"
        echo "$i"
    ) 9>"$LOCK"
}

log_name() {
    # "pbs_ebs.py --degree_lut 2**12 --nu 4 --function tanh" -> pbs_ebs_lut12_nu4_tanh
    local cmd="$1" name
    name=$(echo "$cmd" | awk '{print $1}' | sed 's/\.py$//')
    local lut nu m fn
    lut=$(echo "$cmd" | grep -oP '(?<=--degree_lut 2\*\*)\d+')
    nu=$(echo "$cmd" | grep -oP '(?<=--nu )\d+')
    m=$(echo "$cmd" | grep -oP '(?<=--collapse )\d+')
    fn=$(echo "$cmd" | grep -oP '(?<=--function )\w+')
    name="${name}_lut${lut}"
    [ -n "$nu" ] && name="${name}_nu${nu}"
    [ -n "$m" ] && name="${name}_m${m}"
    echo "${name}_${fn}"
}

worker() {
    local gpu=$1 i cmd name start status
    while :; do
        i=$(next_job)
        [ "$i" -ge "${#JOBS[@]}" ] && break
        cmd=${JOBS[$i]}
        name=$(log_name "$cmd")
        start=$(date +%s)
        echo "[GPU $gpu] $(date '+%F %T') START $name"
        # shellcheck disable=SC2086
        CUDA_VISIBLE_DEVICES=$gpu $PY $cmd > "$LOGDIR/$name.log" 2>&1
        status=$?
        echo "[GPU $gpu] $(date '+%F %T') END   $name (exit $status, $(( $(date +%s) - start ))s)"
        echo "$name exit=$status gpu=$gpu duration=$(( $(date +%s) - start ))s" >> "$SUMMARY"
    done
}

worker 0 &
worker 1 &
wait

rm -f "$COUNTER" "$LOCK"
echo "Done. Summary in $SUMMARY"
