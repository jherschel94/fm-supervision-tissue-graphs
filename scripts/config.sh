set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

DATA=${DATA:-$HOME/data}
BACH=${BACH:-$DATA/BACH/ICIAR2018_BACH_Challenge}
BRACS=${BRACS:-$DATA/BRACS/BRACS_RoI/latest_version}
BCSS=${BCSS:-$DATA/BCSS}

G=${GRAPHS:-graphs}
R=${RESULTS:-results}
WORKERS=${WORKERS:-8}
LABEL_WORKERS=${LABEL_WORKERS:-4}
BATCH="--tan-batch-size 64"
BACH_CAP="--max-batch-pixels 8000000"
export RESULTS=$R

mkdir -p "$G" "$R"

log() { echo "=== $(date '+%F %T') $*"; }

seeds() {
  local first=$1 last=$2; shift 2
  log "start $*"
  for s in $(seq "$first" "$last"); do
    python run_experiment.py "$@" --seed "$s" --n-seeds 1 || echo "!!! FAILED seed $s: $*"
  done
}

folds() {
  log "start $*"
  for _ in $(seq 15); do
    python run_experiment.py "$@" --max-new 1 || echo "!!! FAILED fold: $*"
  done
}
