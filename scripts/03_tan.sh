#!/usr/bin/env bash
source "$(dirname "$0")/config.sh"

FM="--mode tan_distill --teachers uni_mean uni_white"
TOK="--mode tan_distill --teachers uni_tok"
LBL="--mode tan"

D=$G/bracs_tan_teachers.pkl
seeds 0 9 "$D" $FM  $BATCH --num-workers "$WORKERS"       --save-students --out "$R/bracs_tan_distill_multi"
seeds 0 9 "$D" $LBL $BATCH --num-workers "$LABEL_WORKERS" --save-students --out "$R/bracs_tan"
seeds 0 4 "$D" $TOK $BATCH --num-workers "$WORKERS"                       --out "$R/bracs_tan_distill_tok"

D=$G/bcss_tan_teachers.pkl
seeds 0 4 "$D" $FM  --class-balance $BATCH --num-workers "$WORKERS"       --out "$R/bcss_tan_distill_multi"
seeds 0 4 "$D" $LBL --class-balance $BATCH --num-workers "$LABEL_WORKERS" --out "$R/bcss_tan"
seeds 0 4 "$D" $TOK --class-balance $BATCH --num-workers "$WORKERS"       --out "$R/bcss_tan_distill_tok"

D=$G/bach_tan_teachers.pkl
folds "$D" $FM  $BATCH $BACH_CAP --num-workers "$WORKERS"       --out "$R/bach_tan_distill_multi"
folds "$D" $LBL $BATCH $BACH_CAP --num-workers "$LABEL_WORKERS" --out "$R/bach_tan"
folds "$D" $TOK $BATCH $BACH_CAP --num-workers "$WORKERS"       --out "$R/bach_tan_distill_tok"
log "TAN done"
