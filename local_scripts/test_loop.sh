#!/bin/bash

# A
# bash local_scripts/test_loop.sh -n ~/s2dw_data/nets/experiments_1_seeds -l ~/s2dw_data/tests/experiments_1_seeds -p models/hparams/experiments_1_seeds.json --s2dw-cache ~/s2dw_data/s2dw_cached --s1f11-cache ~/s2dw_data/s1f11_cached
# A'
# bash local_scripts/test_loop.sh -n ~/s2dw_data/nets/refined_seeds -l ~/s2dw_data/tests/refined_seeds -p models/hparams/refined_seeds.json --s2dw-cache ~/s2dw_data/s2dw_cached --s1f11-cache ~/s2dw_data/s1f11_cached
# B
# bash local_scripts/test_loop.sh -n ~/s2dw_data/nets/hand_labeled_seeds -l ~/s2dw_data/tests/hand_labeled_seeds -p models/hparams/hand_labeled_seeds.json --sets "s1f11_hand s1f11_bolivia" --s1f11-cache ~/s2dw_data/s1f11_cached
# C
# bash local_scripts/test_loop.sh -n ~/s2dw_data/nets/weak_labeled_seeds -l ~/s2dw_data/tests/weak_labeled_seeds -p models/hparams/weak_labeled_seeds.json --sets "s1f11_hand s1f11_bolivia" --s1f11-cache ~/s2dw_data/s1f11_cached
# D
# bash local_scripts/test_loop.sh -n ~/s2dw_data/nets/fine_tune_seeds -l ~/s2dw_data/tests/fine_tune_seeds -p models/hparams/fine_tune_seeds.json --sets "s1f11_hand s1f11_bolivia" --s1f11-cache ~/s2dw_data/s1f11_cached
# D'
# bash local_scripts/test_loop.sh -n ~/s2dw_data/nets/fine_tune_refined_seeds -l ~/s2dw_data/tests/fine_tune_refined_seeds -p models/hparams/fine_tune_refined_seeds.json --sets "s1f11_hand s1f11_bolivia" --s1f11-cache ~/s2dw_data/s1f11_cached

# Test many checkpoints of one run with test.py, on a local machine with a GPU and the checkpoints on
# local disk (copying them to a cluster job would leave the GPU idle: ~245 MB x 120 checkpoints).
#
#   bash local_scripts/test_loop.sh -n <nets dir> -l <log dir> -p <params.json> [options]
#
# For every id of the params file (or --ids), takes that id's selected checkpoint in the nets dir --
# best_{id:03}_e{epoch}.pth.tar with the highest epoch: train.py / train_s1f11.py keep only the selected
# checkpoint since 2026-12-08, earlier runs their last 3 improvements of validation IoU, so the highest
# epoch is the best either way -- and runs test.py once per test
# set. Each test writes {log dir}/test_{id:03}_{set}.tsv; test.py's full output is appended to
# {log dir}/test_stdout.log. One line per test is printed (water IoU, _iou1).
#
# Options:
#   -n, --nets DIR        checkpoints (best_XXX_eEE.pth.tar), e.g. a copy of /model_pvc/experiments_1_seeds
#   -l, --log-dir DIR     where test_XXX_<set>.tsv go (created if missing), e.g. ~/Desktop/s2dw-logs/experiments_1_seeds
#   -p, --params FILE     the hparams file the run was trained from (experiments_1_seeds.json, refined_seeds.json, ...)
#   --ids "0 30 60 90"    only these ids (default: every id of the params file)
#   --sets "..."          test sets, any of: s2dw s2dw_refined s1f11_hand s1f11_bolivia (default: all four)
#                         s2dw = S2DW testing with Dynamic World labels, s2dw_refined = the same chips with the
#                         refined labels (test.py --labels refined)
#   --s2dw-cache DIR      testing_{bands,masks,refined}.npy        (needed for s2dw, s2dw_refined)
#   --s1f11-cache DIR     s1f11_{test,bolivia}_{bands,masks}.npy  (needed for s1f11_hand, s1f11_bolivia)
#   --gpu N               CUDA device (default 0)
#   --workers N           test.py --num-workers (default 4)
#   --force               rerun tests whose .tsv already exists (default: skip them, so an interrupted run resumes)
#   env PYTHON            interpreter (default python3)
#
# Rows normalized with hand/weak stats (train_s1f11.py arms B, C) can't run on the S2DW test sets (test.py
# refuses: GPUValidationTransform uses the S2DW stats); those tests are skipped with a note.
#
# Examples:
#   bash local_scripts/test_loop.sh -n ~/nets/experiments_1_seeds -l ~/Desktop/s2dw-logs/experiments_1_seeds \
#        -p models/hparams/experiments_1_seeds.json --ids "0 30 60 90" \
#        --s2dw-cache ~/Desktop/s2dw_cached --s1f11-cache ~/Desktop/s1f11_cached_nooffset   # seed 476 of each variant
#   bash local_scripts/test_loop.sh -n ~/nets/refined_seeds -l ~/Desktop/s2dw-logs/refined_seeds \
#        -p models/hparams/refined_seeds.json \
#        --s2dw-cache ~/Desktop/s2dw_cached --s1f11-cache ~/Desktop/s1f11_cached_nooffset   # A', all 120

set -uo pipefail

die() { echo "error: $*" >&2; exit 1; }
abs() { (cd "$(dirname "$1")" 2>/dev/null && echo "$(pwd -P)/$(basename "$1")") || die "no such path: $1"; }

################################################################################
# ARGUMENTS
################################################################################
NETS=""; LOGS=""; PARAMS=""; IDS=""
SETS="s2dw s2dw_refined s1f11_hand s1f11_bolivia"
S2DW_CACHE=""
S1F11_CACHE=""
GPU=0; WORKERS=4; FORCE=0
PYTHON="${PYTHON:-python3}"

while [ "$#" -gt 0 ]; do
  case "$1" in
    -n|--nets)       NETS="$2"; shift 2 ;;
    -l|--log-dir)    LOGS="$2"; shift 2 ;;
    -p|--params)     PARAMS="$2"; shift 2 ;;
    --ids)           IDS="$2"; shift 2 ;;
    --sets)          SETS="$2"; shift 2 ;;
    --s2dw-cache)    S2DW_CACHE="$2"; shift 2 ;;
    --s1f11-cache)   S1F11_CACHE="$2"; shift 2 ;;
    --gpu)           GPU="$2"; shift 2 ;;
    --workers)       WORKERS="$2"; shift 2 ;;
    --force)         FORCE=1; shift ;;
    -h|--help)       sed -n '3,40p' "$0"; exit 0 ;;
    *)               die "unknown argument '$1' (see --help)" ;;
  esac
done
[ -n "$NETS" ] && [ -n "$LOGS" ] && [ -n "$PARAMS" ] || die "-n, -l and -p are required (see --help)"
[ -d "$NETS" ]   || die "no nets dir $NETS"
[ -f "$PARAMS" ] || die "no params file $PARAMS"
mkdir -p "$LOGS" || die "can't create $LOGS"

# test.py RUNS FROM models/ (IMPORTS model.py, dataloader.py): ABSOLUTE PATHS BEFORE THE cd
NETS="$(abs "$NETS")"; LOGS="$(abs "$LOGS")"; PARAMS="$(abs "$PARAMS")"
# A PATH LIKE .venv/bin/python: ABSOLUTE, WITHOUT RESOLVING SYMLINKS (A VENV'S python MUST STAY IN ITS bin/)
if [[ "$PYTHON" == */* ]]; then
  PYTHON="$(cd "$(dirname "$PYTHON")" 2>/dev/null && echo "$(pwd)/$(basename "$PYTHON")")" || die "no interpreter $PYTHON"
fi
cd "$(dirname "${BASH_SOURCE[0]}")/../models" || die "can't cd to models/"
[ -f test.py ] || die "no test.py in $(pwd)"

# TEST SETS -> (test.py --test-set, --labels, cache dir, cache files)
for s in $SETS; do
  [[ "$s" == s2dw* ]]  && [ -z "$S2DW_CACHE" ]  && die "test set $s needs --s2dw-cache"
  [[ "$s" == s1f11* ]] && [ -z "$S1F11_CACHE" ] && die "test set $s needs --s1f11-cache"
  case "$s" in
    s2dw)          need="$S2DW_CACHE/testing_bands.npy $S2DW_CACHE/testing_masks.npy" ;;
    s2dw_refined)  need="$S2DW_CACHE/testing_bands.npy $S2DW_CACHE/testing_refined.npy" ;;
    s1f11_hand)    need="$S1F11_CACHE/s1f11_test_bands.npy $S1F11_CACHE/s1f11_test_masks.npy" ;;
    s1f11_bolivia) need="$S1F11_CACHE/s1f11_bolivia_bands.npy $S1F11_CACHE/s1f11_bolivia_masks.npy" ;;
    *)             die "unknown test set '$s' (s2dw s2dw_refined s1f11_hand s1f11_bolivia)" ;;
  esac
  for f in $need; do [ -f "$f" ] || die "test set $s needs $f"; done
done

################################################################################
# IDS AND THEIR NORMALIZATION (AS test.get_mean_stdd: mean_stdd, ELSE train_set, ELSE s2dw)
################################################################################
ROWS="$("$PYTHON" -c '
import json,sys
for l in open(sys.argv[1]):
    if l.strip():
        r = json.loads(l)
        print(r["id"], r.get("mean_stdd", r.get("train_set") or "s2dw"))
' "$PARAMS")" || die "can't read $PARAMS with $PYTHON"
[ -n "$IDS" ] || IDS="$(echo "$ROWS" | awk '{print $1}')"

norm_of() { echo "$ROWS" | awk -v id="$1" '$1 == id {print $2}'; }

# SELECTED CHECKPOINT OF AN ID: HIGHEST EPOCH, COMPARED AS A NUMBER (hand runs reach e1499)
checkpoint_of() {
  local best="" best_e=-1 f e
  for f in "$NETS"/best_"$1"_e*.pth.tar; do
    [ -f "$f" ] || continue
    e="${f##*_e}"; e="${e%.pth.tar}"
    [[ "$e" =~ ^[0-9]+$ ]] || continue
    if [ "$((10#$e))" -gt "$best_e" ]; then best_e="$((10#$e))"; best="$f"; fi
  done
  echo "$best"
}

iou1_of() { awk -F'\t' 'NR==1{for(i=1;i<=NF;i++) if($i=="_iou1") c=i} NR==2 && c{print $c}' "$1"; }

################################################################################
# RUN
################################################################################
n_ids=$(echo $IDS | wc -w | tr -d ' ')
echo "run      : $(basename "$PARAMS" .json) ($n_ids ids)"
echo "nets     : $NETS"
echo "log dir  : $LOGS   (test.py output appended to test_stdout.log)"
echo "sets     : $SETS"
echo "python   : $PYTHON, gpu $GPU"

DONE=0; SKIPPED=0; FAILED=(); NO_CKPT=()
SECONDS=0
for id in $IDS; do
  pid=$(printf %03d "$((10#$id))")
  norm="$(norm_of "$((10#$id))")"
  [ -n "$norm" ] || { echo "id $pid: not in $(basename "$PARAMS"), skipped" >&2; NO_CKPT+=("$pid"); continue; }
  ck="$(checkpoint_of "$pid")"
  [ -n "$ck" ] || { echo "id $pid: no best_${pid}_e*.pth.tar in $NETS, skipped" >&2; NO_CKPT+=("$pid"); continue; }

  for s in $SETS; do
    case "$s" in
      s2dw)          args=(--data-dir "$S2DW_CACHE"  --test-set s2dw) ;;
      s2dw_refined)  args=(--data-dir "$S2DW_CACHE"  --test-set s2dw --labels refined) ;;
      s1f11_hand)    args=(--data-dir "$S1F11_CACHE" --test-set s1f11_hand) ;;
      s1f11_bolivia) args=(--data-dir "$S1F11_CACHE" --test-set s1f11_bolivia) ;;
    esac
    out="$LOGS/test_${pid}_${s}.tsv"
    label="id $pid $(basename "$ck") $(printf '%-13s' "$s")"

    if [[ "$s" == s2dw* ]] && [ "$norm" != "s2dw" ]; then
      echo "$label skipped: normalization '$norm', the S2DW test sets need s2dw"; SKIPPED=$((SKIPPED+1)); continue
    fi
    if [ -f "$out" ] && [ "$FORCE" = 0 ]; then
      echo "$label iou1 $(iou1_of "$out")  (exists)"; SKIPPED=$((SKIPPED+1)); continue
    fi

    echo "##### $(date '+%F %T') $label" >> "$LOGS/test_stdout.log"
    if "$PYTHON" -u test.py --checkpoint "$ck" --log-dir "$LOGS" -p "$PARAMS" --gpu "$GPU" \
         --num-workers "$WORKERS" "${args[@]}" >> "$LOGS/test_stdout.log" 2>&1 && [ -f "$out" ]; then
      echo "$label iou1 $(iou1_of "$out")"; DONE=$((DONE+1))
    else
      echo "$label FAILED (see test_stdout.log)" >&2; FAILED+=("$pid:$s")
    fi
  done
done

echo
echo "ran $DONE test(s) in ${SECONDS} s, skipped $SKIPPED"
[ "${#NO_CKPT[@]}" -eq 0 ] || echo "ids without a checkpoint: ${NO_CKPT[*]}"
[ "${#FAILED[@]}" -eq 0 ] || { echo "failed: ${FAILED[*]}" >&2; exit 1; }
