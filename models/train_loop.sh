#!/bin/bash

# Train ids start_id..end_id of a params file, one after the other.
#
#   bash train_loop.sh <s2dw|refined|s1f11> <data dir> <log dir> <model dir> <params file> <start id> <end id> [init dir]
#
#   s2dw     train.py, Dynamic World labels (arm A)
#   refined  train.py --labels refined (arm A')
#   s1f11    train_s1f11.py (arms B, C, D)
#
#   init dir (s1f11 only, arm D): checkpoints of the pretraining run; id i starts from <init dir>/best_<i>_e*.pth.tar
#
# Examples (from models/):
#   bash train_loop.sh s2dw ~/Desktop/s2dw_cached ./logs ./nets hparams/experiments_1_seeds.json 0 3
#   bash train_loop.sh s1f11 ~/Desktop/s1f11_cached_nooffset ./logs ./nets hparams/fine_tune_seeds.json 0 3 ~/nets/experiments_1_seeds

usage() {
	echo "usage: bash train_loop.sh <s2dw|refined|s1f11> <data dir> <log dir> <model dir> <params file> <start id> <end id> [init dir]"
	exit 1
}

[ $# -eq 7 ] || [ $# -eq 8 ] || usage

MODE=$1
DATA_DIR=$2
LOG_DIR=$3
MODEL_DIR=$4
PARAMS=$5
START_ID=$6
END_ID=$7
INIT_DIR=$8

case "$MODE" in
	s2dw)    CMD="train.py" ;;
	refined) CMD="train.py --labels refined" ;;
	s1f11)   CMD="train_s1f11.py" ;;
	*)       usage ;;
esac

for ID in $(seq "$START_ID" "$END_ID"); do
	INIT=""
	if [ -n "$INIT_DIR" ]; then
		INIT="--init-checkpoint $(ls "$INIT_DIR"/best_$(printf %03d "$ID")_e*.pth.tar)"
	fi
	python3 $CMD --data-dir "$DATA_DIR" --log-dir "$LOG_DIR" --net-dir "$MODEL_DIR" -p "$PARAMS" --id "$ID" $INIT
done
