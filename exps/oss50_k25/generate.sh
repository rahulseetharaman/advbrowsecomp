#!/bin/bash
# oss50_k25: style-grounded F1 and F2 pages for the same 50 questions as oss50, rank-checked with
# BM25 k1=25, b=1 (the pi-serini setting of the error analysis). Claude Opus 5.5, medium effort.
# Specs, agent-style queries and closed-book guesses (gpt-oss-120b + Opus) are copied from oss50:
# they don't depend on BM25 or page style.
#   bash exps/oss50_k25/generate.sh      (re-running skips questions already done)
set -uo pipefail
EXP_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$EXP_DIR/../../scripts/env.sh"
set -a; source "$HOME/.config/advbench/anthropic.env"; set +a   # ANTHROPIC_API_KEY (kept out of the repo)
export ADV_EXP=oss50_k25 ADV_MODEL=opus ADV_MAX_EFFORT=medium ADV_FORCE_EFFORT=medium
export ADV_ANTHROPIC_CONCURRENCY=${ADV_ANTHROPIC_CONCURRENCY:-4}
export ADV_BM25_K1=25 ADV_BM25_B=1        # rank checks match the agent's retriever
export ADV_STYLE_GROUNDING=1 ADV_STYLE_N=2 ADV_STYLE_CHARS=2500
cd "$REPO/src/advbench"

fam() {
  local f=$1
  "$PY" gen_$f.py
  "$PY" fix_contrast.py $f
  "$PY" gate.py $f
  "$PY" realism_probe.py $f 30
}
fam f1 > "$EXP_DIR/logs/f1.log" 2>&1 &
fam f2 > "$EXP_DIR/logs/f2.log" 2>&1 &
wait
echo "generation done"
