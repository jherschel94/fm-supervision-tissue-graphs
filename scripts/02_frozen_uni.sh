#!/usr/bin/env bash
source "$(dirname "$0")/config.sh"

for fm in mean white avg context tokenpool; do
  seeds 0 4 "$G/bracs_uni_$fm.pkl" --mode frozen                 --out "$R/bracs_uni_$fm"
  seeds 0 4 "$G/bcss_uni_$fm.pkl"  --mode frozen --class-balance --out "$R/bcss_uni_$fm"
done
for fm in mean white context tokenpool; do
  folds "$G/bach_uni_$fm.pkl" --mode frozen --out "$R/bach_uni_$fm"
done
log "frozen UNI done"
