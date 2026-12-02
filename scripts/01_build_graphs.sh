#!/usr/bin/env bash
source "$(dirname "$0")/config.sh"

build() {
  local ds=$1 out=$2; shift 2
  [[ -e $out ]] && { log "exists $out"; return; }
  log "build $out"
  case $ds in
    bach)  python build_bach_graphs.py  "$BACH"  --out "$out" --n-superpixels 800 --workers "$WORKERS" "$@" ;;
    bracs) python build_bracs_graphs.py "$BRACS" --out "$out" --n-superpixels 250 --workers "$WORKERS" "$@" ;;
    bcss)  python build_bcss_graphs.py  "$BCSS"  --out "$out" --target-area 3600  --workers "$WORKERS" "$@" ;;
  esac || { echo "!!! FAILED $out"; exit 1; }
}

for ds in bach bracs bcss; do
  build "$ds" "$G/${ds}_tan_raw.pkl" --tan-crops
  for fm in mean white tokenpool context; do
    build "$ds" "$G/${ds}_uni_$fm.pkl" --cnn-embeddings --embedding-model uni --fill-mode "$fm"
  done
  python check_segmentation.py "$G/${ds}_uni_mean.pkl" "$G/${ds}_uni_white.pkl" \
         "$G/${ds}_uni_tokenpool.pkl" "$G/${ds}_uni_context.pkl" || { echo "!!! segmentation mismatch in $ds"; exit 1; }
  [[ -e $G/${ds}_tan_teachers.pkl ]] || python attach_teacher.py "$G/${ds}_tan_raw.pkl" \
      --teacher uni_mean="$G/${ds}_uni_mean.pkl" uni_white="$G/${ds}_uni_white.pkl" uni_tok="$G/${ds}_uni_tokenpool.pkl" \
      --out "$G/${ds}_tan_teachers.pkl"
  [[ -e $G/${ds}_uni_avg.pkl ]] || python make_uni_avg.py "$G/${ds}_uni_mean.pkl" "$G/${ds}_uni_white.pkl" \
      --out "$G/${ds}_uni_avg.pkl"
done
log "graphs done"
