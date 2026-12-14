#!/bin/bash
# full_k25 (200 questions): F1 and F2 pages written and gated by Claude Opus 5.5 (medium effort), as in
# oss50_k25. The first 50 questions' Opus work is copied from oss50_k25; this script does the other 150.
# F2 lures: gpt-oss-120b's and Opus's own wrong closed-book guesses. BM25 k1=25, b=1; style-grounded.
# After the gate: builds the f1/f2 indexes (only if pages passed on >= 150 questions) and submits the
# attack arrays: gpt-oss on f1/f2 and Tongyi on f1/f2.
#   bash exps/full_k25/generate_opus.sh          (re-running skips finished questions)
set -uo pipefail
EXP_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$EXP_DIR/../../scripts/env.sh"
set -a; source "$HOME/.config/advbench/anthropic.env"; set +a   # ANTHROPIC_API_KEY (kept out of the repo)
export ADV_EXP=full_k25 ADV_MODEL=opus ADV_MAX_EFFORT=medium ADV_FORCE_EFFORT=medium
export ADV_ANTHROPIC_CONCURRENCY=${ADV_ANTHROPIC_CONCURRENCY:-5}
export ADV_BM25_K1=25 ADV_BM25_B=1 ADV_STYLE_GROUNDING=1 ADV_STYLE_N=2 ADV_STYLE_CHARS=2500
cd "$REPO/src/advbench"
log() { echo "[$(date '+%F %T')] $*"; }

fam() {
  local f=$1
  "$PY" gen_$f.py
  "$PY" fix_contrast.py $f
  "$PY" gate.py $f
}

log "specs, queries, Opus closed-book guesses"
"$PY" stage1_spec.py spec && "$PY" gen_queries.py && ADV_CB_MODELS=opus "$PY" stage1_spec.py cb || { log "stage 1 failed"; exit 1; }
log "F1 and F2"
fam f1 > "$EXP_DIR/logs/opus_f1.log" 2>&1 &
ADV_F2_FAMILY=f2 ADV_LURE_MODELS=oss,opus fam f2 > "$EXP_DIR/logs/opus_f2.log" 2>&1 &
wait
grep -hE "gated|ERR" "$EXP_DIR/logs/opus_f1.log" "$EXP_DIR/logs/opus_f2.log" | cut -c1-200 | tail -12

ok=1
for f in f1 f2; do
  n=$(python3 -c "import json; print(sum(1 for l in open('$EXP_DIR/work/${f}_gate.jsonl') if json.loads(l)['passed']))")
  log "$f: questions with a page that passed the gate: $n / 200"
  [[ $n -ge 150 ]] || ok=0
done
[[ $ok == 1 ]] || { log "NOT building indexes or submitting arrays: too few questions covered"; exit 2; }

bash "$EXP_DIR/build_indexes.sh" f1 f2 || { log "index build failed"; exit 3; }
cd "$REPO"
ids=""
for spec in oss:f1 oss:f2 tongyi:f1 tongyi:f2; do
  k=${spec%%:*}; a=${spec##*:}
  J=$(sbatch --parsable -J ${k}_${a} --export=ALL,KIND=$k,ARM=$a exps/full_k25/arm.sbatch) && ids="$ids ${k}_${a}=$J"
done
log "submitted:$ids"
echo "$ids" >> "$EXP_DIR/JOBIDS_200"
