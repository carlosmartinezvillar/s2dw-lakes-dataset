#!/bin/bash

# Pod-side entry point for one training run on the REFINED labels
# (models/train.py --labels refined), launched by k8s/kube_launcher.sh through
# k8s/train_refined_template.yml:
#
#   ./k8s/kube_launcher.sh train_refined ./models/hparams/<file>.json <start-id> <end-id>
#
# Same as k8s/train.sh except that it copies {training,validation}_refined.npy
# (refine_labels.py masks, cached in the same chip order as the bands) instead
# of the Dynamic World {split}_masks.npy. Outputs go to /model_pvc/<out> and /log_pvc/<out>:
# <out> = RUN_NAME when it starts with 'refined' (refined_seeds -> refined_seeds), else
# ${RUN_NAME}_refined (experiments_1 -> experiments_1_refined), so it never overwrites the
# Dynamic World runs of the same hyperparameter file.

set -euo pipefail

: "${RUN_NAME:?Set RUN_NAME env var, e.g. experiments_1}"
: "${WORKERS:?Set WORKERS env var}"
: "${MODEL_ID:?Set MODEL_ID env var}"

# 10# FORCES BASE 10 -- printf TREATS A LEADING ZERO AS OCTAL, SO A PADDED
# MODEL_ID LIKE 008 ERRORS OUT AND 010 SILENTLY BECOMES 008.
MODEL_ID_PADDED=$(printf "%03d" "$((10#$MODEL_ID))")

# RESOLVED FROM THIS SCRIPT, NOT THE CWD: THE JOB TEMPLATE ALREADY cd's INTO
# THE CLONE BEFORE CALLING US, SO A RELATIVE PATH WOULD LOOK ONE LEVEL TOO DEEP.
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

CHIPS_PVC="/chips_pvc"
MODEL_PVC="/model_pvc"
LOG_PVC="/log_pvc"
CACHE_DIR="/cache"

# train.py --data-dir IS THE DIRECTORY HOLDING {training,validation}_{bands,refined}.npy
DATA_DIR="${CACHE_DIR}"
NET_DIR="${CACHE_DIR}/model"
LOG_DIR="${CACHE_DIR}/logs"
PARAMS_FILE="./hparams/${RUN_NAME}.json"   # RELATIVE TO models/, WHERE train.py RUNS

# A refined* PARAMS FILE IS ONLY TRAINED ON REFINED LABELS: KEEP ITS NAME. ANY OTHER FILE (e.g. experiments_1)
# ALSO HAS DW RUNS UNDER ITS NAME: SUFFIX _refined TO KEEP THE TWO APART
case "$RUN_NAME" in
  refined*) OUT_NAME="${RUN_NAME}" ;;
  *)        OUT_NAME="${RUN_NAME}_refined" ;;
esac
MODEL_OUT_DIR="${MODEL_PVC}/${OUT_NAME}"
LOG_OUT_DIR="${LOG_PVC}/${OUT_NAME}"

DONE_MARKER="${LOG_OUT_DIR}/model_${MODEL_ID_PADDED}.done"
FAIL_MARKER="${LOG_OUT_DIR}/model_${MODEL_ID_PADDED}.failed"
STDOUT_LOG_LOCAL="${LOG_DIR}/model_${MODEL_ID_PADDED}_stdout.log"
STDOUT_LOG_PVC="${LOG_OUT_DIR}/model_${MODEL_ID_PADDED}_stdout.log"

mkdir -p "$MODEL_OUT_DIR" "$LOG_OUT_DIR"

# A RERUN STARTS FROM A CLEAN STATE: NO STALE MARKERS, NO OLD STDOUT APPENDED TO
rm -f "$DONE_MARKER" "$FAIL_MARKER" "$STDOUT_LOG_PVC"

# dd WITH 64M BLOCKS, NOT cp: cp READS THE CEPHFS PVC IN 128K BLOCKS (~60 MiB/s MEASURED
# 2026-12-02); 64M BLOCKS GIVE ~250 MiB/s. ONE FILE AT A TIME: 16 PARALLEL STREAMS FROM ONE POD
# DROPPED TO ~13 MiB/s, SO MANY PODS COPYING AT ONCE ALSO SLOW EACH OTHER DOWN.
fetch() {
  dd if="${CHIPS_PVC}/$1" of="${CACHE_DIR}/$1" bs=64M status=none
}

echo "Copying dataset files..."
SECONDS=0
for split in training validation; do
  fetch "${split}_bands.npy"
  fetch "${split}_refined.npy"
done
echo "Copied in ${SECONDS} s"

mkdir -p "$NET_DIR" "$LOG_DIR"

# train.py IMPORTS model.py AND dataloader.py AS SIBLINGS, SO IT RUNS FROM models/
cd "$REPO_DIR/models"

# MIRROR STDOUT TO THE PVC IN THE BACKGROUND -- tee writes to local disk only,
# so the training loop never blocks on network I/O; this process copies new
# lines over to the PVC as they appear, keeping crash logs visible without
# the per-print latency hit.
touch "$STDOUT_LOG_LOCAL"
tail -F "$STDOUT_LOG_LOCAL" >> "$STDOUT_LOG_PVC" &
TAIL_PID=$!

# COPY ONE FILE INTO A PVC DIR AND CHECK IT. ON A FULL PVC (CEPH QUOTA) cp CREATED THE FILES BUT
# WROTE NOTHING: 2026-12-08, 267 EMPTY CHECKPOINTS IN /model_pvc/experiments_1_seeds, HIDDEN BY THE
# OLD "cp ... 2>/dev/null || true" AND MARKED .done. SO EACH COPY IS FLUSHED (sync, WHICH FAILS IF THE
# WRITE DID) AND ITS SIZE COMPARED WITH THE SOURCE; A BAD COPY IS REMOVED, NOT LEFT AS AN EMPTY FILE.
copy_checked() {
  local src="$1" dst="$2/$(basename "$1")" a b
  if ! cp "$src" "$dst" || ! sync "$dst"; then
    echo "error: copying $src to $dst failed" >&2; rm -f "$dst"; return 1
  fi
  a=$(stat -c %s "$src"); b=$(stat -c %s "$dst")
  if [ "$a" != "$b" ]; then
    echo "error: $dst has $b bytes, $src has $a" >&2; rm -f "$dst"; return 1
  fi
  echo "$src -> $dst ($a bytes)"
}

# CHECKPOINTS AND LOGS TO THE PVCs. FILENAMES CARRY THE EPOCH (best_<id>_e<epoch>.pth.tar), SO A
# RERUN'S NEW CHECKPOINTS DON'T REPLACE THE OLD ONES: THE OLD ONES OF THIS ID ARE REMOVED ONLY AFTER
# EVERY NEW FILE IS COPIED AND CHECKED, SO A FAILED COPY KEEPS THE LAST GOOD ONES.
save_outputs() {
  local f ok=0 new=()
  for f in "${NET_DIR}"/*.pth.tar; do [ -f "$f" ] && new+=("$(basename "$f")"); done
  if [ "${#new[@]}" -eq 0 ]; then echo "error: no checkpoint in ${NET_DIR}" >&2; return 1; fi
  for f in "${new[@]}"; do copy_checked "${NET_DIR}/$f" "$MODEL_OUT_DIR" || ok=1; done
  for f in "${LOG_DIR}"/*.tsv; do
    [ -f "$f" ] || continue
    copy_checked "$f" "$LOG_OUT_DIR" || ok=1
  done
  [ "$ok" -eq 0 ] || return 1
  for f in "${MODEL_OUT_DIR}"/*_"${MODEL_ID_PADDED}"_e*.pth.tar; do
    [ -f "$f" ] || continue
    case " ${new[*]} " in *" $(basename "$f") "*) ;; *) rm -f "$f" ;; esac
  done
}

on_exit() {
  status=$?
  kill "$TAIL_PID" 2>/dev/null || true
  # A RUN WHOSE OUTPUTS DIDN'T REACH THE PVC FAILED: NON-ZERO EXIT (THE JOB SHOWS Failed; WITH
  # backoffLimit 1 IT IS RETRIED ONCE) AND .failed INSTEAD OF .done
  if [ "$status" -eq 0 ] && ! save_outputs 2>&1 | tee -a "$STDOUT_LOG_LOCAL"; then
    echo "error: outputs not saved to the PVCs (full?): marking the run failed" | tee -a "$STDOUT_LOG_LOCAL" >&2
    status=1
  fi
  cp "$STDOUT_LOG_LOCAL" "$STDOUT_LOG_PVC" 2>/dev/null || true # BEST EFFORT: ALSO MIRRORED DURING THE RUN
  if [ "$status" -eq 0 ]; then
    touch "$DONE_MARKER"
  else
    touch "$FAIL_MARKER" || true
  fi
  exit "$status"
}
trap on_exit EXIT

# kubectl delete SENDS SIGTERM: EXIT THROUGH on_exit SO THE .failed MARKER IS WRITTEN
trap 'exit 143' TERM INT

# BACKGROUND + wait: BASH DEFERS TRAPS UNTIL A FOREGROUND COMMAND RETURNS, BUT
# wait IS INTERRUPTED BY THEM. wait $! STILL RETURNS THE PIPEFAIL STATUS.
python3 -u train.py \
  --data-dir "$DATA_DIR" \
  --net-dir "$NET_DIR" \
  --log-dir "$LOG_DIR" \
  --num-workers "$WORKERS" \
  --params "$PARAMS_FILE" \
  --id "$MODEL_ID" \
  --labels refined 2>&1 | tee "$STDOUT_LOG_LOCAL" &
wait $!
