#!/usr/bin/env bash
source "$(dirname "$0")/config.sh"

for kind in tan_distill_multi tan; do
  for s in 5 6 7 8 9; do
    ck=$R/bracs_$kind/student_seed$s.pt
    [[ -e $ck ]] || { echo "!!! missing $ck (run 03_tan.sh first)"; continue; }
    log "cross-task $ck"
    python run_experiment.py "$G/bcss_tan_teachers.pkl" --mode frozen_student --student-ckpt "$ck" \
           --class-balance --seed "$s" --n-seeds 1 --out "$R/xfer_bracs2bcss_$kind" || echo "!!! FAILED bcss $ck"
    python run_experiment.py "$G/bach_tan_teachers.pkl" --mode frozen_student --student-ckpt "$ck" \
           --out "$R/xfer_bracs2bach_${kind}_s$s" || echo "!!! FAILED bach $ck"
  done
done
log "cross-task done"
