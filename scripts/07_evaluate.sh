#!/usr/bin/env bash
source "$(dirname "$0")/config.sh"

args=()
for f in "$R"/*/result.json "$R"/*/paired_results.csv; do
  [[ -e $f ]] && args+=("$(basename "$(dirname "$f")")=$f")
done
python gather_results.py --results "${args[@]}" --out "$R/summary.csv"
python check_all_results.py > /dev/null
python stats_midl.py | tee "$R/all_pvalues.txt"
log "evaluation written to $R/summary.csv, $R/all_results.txt, $R/all_pvalues.txt"
