#!/bin/bash

# Pod-side entry point for one Sen1Floods11 training run (models/train_s1f11.py: arms B, C, D),
# launched by k8s/kube_launcher.sh through k8s/train_s1f11_template.yml:
#
#   ./k8s/kube_launcher.sh train_s1f11 ./models/hparams/hand_labeled.json 0 19
#
# Reads RUN_NAME / MODEL_ID / WORKERS (and optionally S1F11_SRC) from the env, copies the
# Sen1Floods11 caches the row needs off the PVC, and trains row "id" == $MODEL_ID of
# models/hparams/$RUN_NAME.json:
#   train_set hand -> s1f11_train_*, weak -> s1f11_weak_*, plus s1f11_valid_* (model selection),
#   each {bands,masks}.npy + ids.txt (dataloader.build_cached_s1f11).
# Checkpoints go to /model_pvc/$RUN_NAME, logs (epochs_XXX.tsv, chips_XXX.txt, stdout) to
# /log_pvc/$RUN_NAME, with a .done or .failed marker. Arm D rows (pretrain s2dw|refined) start from a
# checkpoint read where it is, e.g. id 34 of fine_tune_seeds from /model_pvc/experiments_1_seeds/best_034_eEE.pth.tar.

set -euo pipefail

: "${RUN_NAME:?Set RUN_NAME env var, e.g. hand_labeled}"
: "${WORKERS:?Set WORKERS env var}"
: "${MODEL_ID:?Set MODEL_ID env var}"

# 10# FORCES BASE 10 -- printf TREATS A LEADING ZERO AS OCTAL, SO A PADDED
# MODEL_ID LIKE 008 ERRORS OUT AND 010 SILENTLY BECOMES 008.
MODEL_ID_PADDED=$(printf "%03d" "$((10#$MODEL_ID))")

# RESOLVED FROM THIS SCRIPT, NOT THE CWD: THE JOB TEMPLATE ALREADY cd's INTO
# THE CLONE BEFORE CALLING US, SO A RELATIVE PATH WOULD LOOK ONE LEVEL TOO DEEP.
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# DIRECTORY WITH THE s1f11_* CACHES (THE TEMPLATE MOUNTS THE sen1floods11 PVC AT /s1f11_pvc)
S1F11_SRC="${S1F11_SRC:-/s1f11_pvc}"
MODEL_PVC="/model_pvc"
LOG_PVC="/log_pvc"
CACHE_DIR="/cache"

# train_s1f11.py --data-dir IS THE DIRECTORY HOLDING THE s1f11_* CACHES
DATA_DIR="${CACHE_DIR}"
NET_DIR="${CACHE_DIR}/model"
LOG_DIR="${CACHE_DIR}/logs"
PARAMS_REL="./hparams/${RUN_NAME}.json"   # RELATIVE TO models/, WHERE train_s1f11.py RUNS
PARAMS_ABS="${REPO_DIR}/models/hparams/${RUN_NAME}.json"

MODEL_OUT_DIR="${MODEL_PVC}/${RUN_NAME}"
LOG_OUT_DIR="${LOG_PVC}/${RUN_NAME}"

DONE_MARKER="${LOG_OUT_DIR}/model_${MODEL_ID_PADDED}.done"
FAIL_MARKER="${LOG_OUT_DIR}/model_${MODEL_ID_PADDED}.failed"
STDOUT_LOG_LOCAL="${LOG_DIR}/model_${MODEL_ID_PADDED}_stdout.log"
STDOUT_LOG_PVC="${LOG_OUT_DIR}/model_${MODEL_ID_PADDED}_stdout.log"

[ -f "$PARAMS_ABS" ] || { echo "error: no params file $PARAMS_ABS" >&2; exit 1; }

# FROM THE ROW: train_set, pretrain (none = FROM SCRATCH), encoder-decoder AND init_id (ARM E, ELSE id)
read -r TRAIN_SET PRETRAIN ARCH INIT_ID <<< "$(python3 -c '
import json,sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
row  = [r for r in rows if r["id"] == int(sys.argv[2])]
if row: print(row[0].get("train_set",""), row[0].get("pretrain","none"), row[0]["encoder"] + "-" + row[0]["decoder"], "%03d" % row[0].get("init_id",row[0]["id"]))
' "$PARAMS_ABS" "$((10#$MODEL_ID))")"

# TRAINING CACHE FROM train_set (train_s1f11.TRAIN_CACHE); VALIDATION IS ALWAYS s1f11_valid
case "$TRAIN_SET" in
  hand) TRAIN_CACHE="s1f11_train" ;;
  weak) TRAIN_CACHE="s1f11_weak" ;;
  *)    echo "error: id $MODEL_ID of $RUN_NAME.json has train_set '$TRAIN_SET' (want hand or weak, or the id is missing)" >&2; exit 1 ;;
esac

# ARM D: STARTING WEIGHTS FROM pretrain. *_seeds FILES: D RUN i STARTS FROM PRETRAINING RUN i, E FROM RUN init_id.
# fine_tune (LR SWEEP, ALL SEED 476): FROM THE SEED-476 RUN OF THE SAME encoder-decoder IN experiments_1_seeds.
INIT_ARGS=()
if [ "$PRETRAIN" != "none" ]; then
  case "$PRETRAIN" in
    s2dw)    INIT_RUN="experiments_1_seeds" ;;
    refined) INIT_RUN="refined_seeds" ;;
    *)       echo "error: id $MODEL_ID of $RUN_NAME.json has pretrain '$PRETRAIN' (want s2dw or refined)" >&2; exit 1 ;;
  esac
  if [ "$RUN_NAME" = "fine_tune" ]; then
    case "$ARCH" in
      cnn-cnn) INIT_ID=000 ;;
      cnn-vit) INIT_ID=030 ;;
      vit-cnn) INIT_ID=060 ;;
      vit-vit) INIT_ID=090 ;;
      *)       echo "error: no seed-476 run for $ARCH in experiments_1_seeds" >&2; exit 1 ;;
    esac
  fi
  INIT_ARGS=(--init-checkpoint "$(ls "$MODEL_PVC/$INIT_RUN"/best_"$INIT_ID"_e*.pth.tar)")
  echo "Initial weights: ${INIT_ARGS[1]}"
fi

mkdir -p "$MODEL_OUT_DIR" "$LOG_OUT_DIR"

# A RERUN STARTS FROM A CLEAN STATE: NO STALE MARKERS, NO OLD STDOUT APPENDED TO
rm -f "$DONE_MARKER" "$FAIL_MARKER" "$STDOUT_LOG_PVC"

# dd WITH 64M BLOCKS, NOT cp: cp READS THE CEPHFS PVC IN 128K BLOCKS (~60 MiB/s MEASURED
# 2026-12-02); 64M BLOCKS GIVE ~250 MiB/s. ONE FILE AT A TIME: 16 PARALLEL STREAMS FROM ONE POD
# DROPPED TO ~13 MiB/s, SO MANY PODS COPYING AT ONCE ALSO SLOW EACH OTHER DOWN.
fetch() {
  [ -f "${S1F11_SRC}/$1" ] || { echo "error: ${S1F11_SRC}/$1 not found (set S1F11_SRC in the job template)" >&2; exit 1; }
  dd if="${S1F11_SRC}/$1" of="${CACHE_DIR}/$1" bs=64M status=none
}

echo "Copying dataset files (train_set ${TRAIN_SET})..."
SECONDS=0
for cache in "$TRAIN_CACHE" s1f11_valid; do
  fetch "${cache}_bands.npy"
  fetch "${cache}_masks.npy"
  fetch "${cache}_ids.txt"
done
echo "Copied in ${SECONDS} s"

mkdir -p "$NET_DIR" "$LOG_DIR"

# train_s1f11.py IMPORTS model.py AND dataloader.py AS SIBLINGS, SO IT RUNS FROM models/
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
  for f in "${LOG_DIR}"/*.tsv "${LOG_DIR}"/chips_*.txt; do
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
python3 -u train_s1f11.py \
  --data-dir "$DATA_DIR" \
  "${INIT_ARGS[@]}" \
  --net-dir "$NET_DIR" \
  --log-dir "$LOG_DIR" \
  --num-workers "$WORKERS" \
  --params "$PARAMS_REL" \
  --id "$MODEL_ID" 2>&1 | tee "$STDOUT_LOG_LOCAL" &
wait $!
