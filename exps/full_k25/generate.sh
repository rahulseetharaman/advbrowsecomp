#!/bin/bash
# full_k25: style-grounded F1 and F2 pages for all 814 eligible BrowseComp-Plus questions, rank-checked
# with BM25 k1=25, b=1. Claude Opus 5.5, medium effort. The 50 oss50_k25 questions come first in
# questions.json and their work files are copied in, so only the other 764 are generated.
#   bash exps/full_k25/generate.sh A   specs, agent-style queries, F1 (generate, contrast fix, gate)
#   bash exps/full_k25/generate.sh B   Opus closed-book guesses, then F2 (needs gpt-oss guesses: cb.sbatch)
# Re-running a stage skips questions already done. No realism probe at this scale (see oss50_k25).
set -uo pipefail
EXP_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$EXP_DIR/../../scripts/env.sh"
set -a; source "$HOME/.config/advbench/anthropic.env"; set +a   # ANTHROPIC_API_KEY (kept out of the repo)
export ADV_EXP=full_k25 ADV_MODEL=opus ADV_MAX_EFFORT=medium ADV_FORCE_EFFORT=medium
export ADV_ANTHROPIC_CONCURRENCY=${ADV_ANTHROPIC_CONCURRENCY:-6}
export ADV_BM25_K1=25 ADV_BM25_B=1
export ADV_STYLE_GROUNDING=1 ADV_STYLE_N=2 ADV_STYLE_CHARS=2500
cd "$REPO/src/advbench"

fam() {
  local f=$1
  "$PY" gen_$f.py
  "$PY" fix_contrast.py $f
  "$PY" gate.py $f
}

case "${1:-A}" in
  A)
    "$PY" stage1_spec.py spec && "$PY" gen_queries.py || exit 1
    fam f1 > "$EXP_DIR/logs/f1.log" 2>&1 ;;
  B)
    n=$(grep -c '"model": "oss"' "$EXP_DIR/work/closedbook.jsonl" 2>/dev/null || echo 0)
    [[ $n -ge 150 ]] || { echo "only $n gpt-oss closed-book guesses; run cb.sbatch first"; exit 1; }
    ADV_CB_MODELS=opus "$PY" stage1_spec.py cb || exit 1
    fam f2 > "$EXP_DIR/logs/f2.log" 2>&1 ;;
esac
echo "stage ${1:-A} done"
