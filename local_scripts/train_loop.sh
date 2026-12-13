#!/bin/bash

# Train ids start_id..end_id of a params file, one after the other.
#
#   bash train_loop.sh <s2dw|refined|s1f11> <data dir> <log dir> <model dir> <params file> <start id> <end id>
#
#   s2dw     train.py, Dynamic World labels (arm A)
#   refined  train.py --labels refined (arm A')
#   s1f11    train_s1f11.py (arms B, C, D)
#
# Checkpoints go to <model dir>/<run>, logs to <log dir>/<run> (<run> = params file name without .json).
# Rows with pretrain (arm D) start from the same id in <model dir>/experiments_1_seeds (s2dw) or
# <model dir>/refined_seeds (refined).
#
# Example (from models/):
#   bash train_loop.sh s2dw ~/Desktop/s2dw_cached ./logs ./nets hparams/experiments_1_seeds.json 0 3

usage() {
	echo "usage: bash train_loop.sh <s2dw|refined|s1f11> <data dir> <log dir> <model dir> <params file> <start id> <end id>"
	exit 1
}

# pretrain (none IF ABSENT) AND encoder-decoder OF ROW <id> OF <params file>
get_json_hyperparameters() {
	python3 -c 'import json,sys; r={r["id"]: r for r in map(json.loads,open(sys.argv[1]))}[int(sys.argv[2])]; print(r.get("pretrain","none"), r["encoder"]+"-"+r["decoder"])' "$1" "$2"
}

# ID OF THE PRETRAINING CHECKPOINT FOR ROW <id> OF <run>: THE SAME ID, EXCEPT fine_tune (LR SWEEP,
# ALL SEED 476): THE SEED-476 RUN OF THE SAME encoder-decoder IN experiments_1_seeds
get_checkpoint_id() {
	local run=$1 id=$2 arch=$3
	if [ "$run" = "fine_tune" ]; then
		case "$arch" in
			cnn-cnn) echo 000 ;;
			cnn-vit) echo 030 ;;
			vit-cnn) echo 060 ;;
			vit-vit) echo 090 ;;
		esac
	else
		printf %03d "$id"
	fi
}

# CHECK ARGV
[ $# -eq 7 ] || usage

# LOAD ARGV
MODE=$1
DATA_DIR=$2
LOG_DIR=$3
MODEL_DIR=$4
PARAMS=$5
START_ID=$6
END_ID=$7

case "$MODE" in
	s2dw)    CMD="train.py" ;;
	refined) CMD="train.py --labels refined" ;;
	s1f11)   CMD="train_s1f11.py" ;;
	*)       usage ;;
esac

# THE 'RUN. THIS MEANS ONE OF:
#   experiments_1
#   experiments_1_seeds
#   refined
#   refined_seeds 
#   hand_labeled
#   hand_labeled_seeds 
#   weak_labeled
#   weak_labeled_seeds
#   fine_tune
#   fine_tune_seeds
#   fine_tune_refined_seeds
RUN=$(basename "$PARAMS" .json)
mkdir -p "$MODEL_DIR/$RUN" "$LOG_DIR/$RUN"   # train*.py NEEDS --net-dir AND --log-dir TO EXIST

for ID in $(seq "$START_ID" "$END_ID"); do
	# ARM D
  # fine_tune_seeds: pretrain s2dw|refined -> SAME ID IN <model dir>/experiments_1_seeds|refined_seeds;
	# fine_tune:       Seed 476 RUN OF THE SAME encoder-decoder
	INIT=""
	read -r PRETRAIN ARCH <<< "$(get_json_hyperparameters "$PARAMS" "$ID")"
	INIT_ID=$(get_checkpoint_id "$RUN" "$ID" "$ARCH")

  # IF PRETRAIN SET, SET CHECKPOINT PATH AND FLAG
	case "$PRETRAIN" in
		s2dw)    INIT="--init-checkpoint $(ls "$MODEL_DIR"/experiments_1_seeds/best_${INIT_ID}_e*.pth.tar)" ;;
		refined) INIT="--init-checkpoint $(ls "$MODEL_DIR"/refined_seeds/best_${INIT_ID}_e*.pth.tar)" ;;
	esac

  # RUN
	# STDOUT TO <log dir>/<run>/model_XXX_stdout.log; model_XXX.done ONLY IF THE RUN SUCCEEDED
	OUT="$LOG_DIR/$RUN/model_$(printf %03d "$ID")"
	rm -f "$OUT.done"
	python3 -u $CMD --data-dir "$DATA_DIR" --log-dir "$LOG_DIR/$RUN" --net-dir "$MODEL_DIR/$RUN" -p "$PARAMS" --id "$ID" $INIT 2>&1 | tee "${OUT}_stdout.log"
	[ "${PIPESTATUS[0]}" -eq 0 ] && touch "$OUT.done"
done
