#!/usr/bin/env bash
source "$(dirname "$0")/config.sh"

FM="--mode resnet18_distill --teachers uni_mean uni_white"
LBL="--mode resnet18"

for kind in FM LBL; do
  args=${!kind}; suffix=$([[ $kind == FM ]] && echo _distill_multi || echo "")
  seeds 0 4 "$G/bracs_tan_teachers.pkl" $args                 $BATCH --num-workers "$WORKERS" --out "$R/bracs_resnet18$suffix"
  seeds 0 4 "$G/bcss_tan_teachers.pkl"  $args --class-balance $BATCH --num-workers "$WORKERS" --out "$R/bcss_resnet18$suffix"
  folds     "$G/bach_tan_teachers.pkl"  $args                 $BATCH --num-workers "$WORKERS" --out "$R/bach_resnet18$suffix"
done
log "ResNet18 done"
