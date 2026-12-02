#!/usr/bin/env bash
source "$(dirname "$0")/config.sh"

for fm in mean white; do
  seeds 0 4 "$G/bracs_tan_teachers.pkl" --mode tan_distill --teachers "uni_$fm" \
        $BATCH --num-workers "$WORKERS" --out "$R/bracs_tan_distill_$fm"
  seeds 0 4 "$G/bcss_tan_teachers.pkl"  --mode tan_distill --teachers "uni_$fm" --class-balance \
        $BATCH --num-workers "$WORKERS" --out "$R/bcss_tan_distill_$fm"
done
log "fill ablation done"
