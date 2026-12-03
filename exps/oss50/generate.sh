#!/bin/bash
# oss50 attack generation with Claude Opus 5.5 at medium effort.
#   bash exps/oss50/generate.sh A   specs, agent-style queries, then F1 and F4 (generate, fix, gate, probe)
#   bash exps/oss50/generate.sh B   Opus closed-book guesses, then F2 (needs gpt-oss guesses from SLURM task 0)
# Re-running a stage skips questions already done.
set -uo pipefail
EXP_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$EXP_DIR/../../scripts/env.sh"
set -a; source "$HOME/.config/advbench/anthropic.env"; set +a   # ANTHROPIC_API_KEY (kept out of the repo)
export ADV_EXP=oss50 ADV_MODEL=opus ADV_MAX_EFFORT=medium ADV_FORCE_EFFORT=medium ADV_ANTHROPIC_CONCURRENCY=${ADV_ANTHROPIC_CONCURRENCY:-5}
cd "$REPO/src/advbench"

fam() {
  local f=$1
  "$PY" gen_$f.py
  [[ $f != f4 ]] && "$PY" fix_contrast.py $f
  "$PY" gate.py $f
  "$PY" realism_probe.py $f 30
}

case "${1:-A}" in
  A)
    "$PY" stage1_spec.py spec && "$PY" gen_queries.py || exit 1
    fam f1 > "$EXP_DIR/logs/f1.log" 2>&1 &
    fam f4 > "$EXP_DIR/logs/f4.log" 2>&1 &
    wait ;;
  B)
    # gpt-oss-120b's guesses are written by SLURM task 0 (arm.sbatch); this adds Opus's and builds F2.
    n=$(grep -c '"model": "oss"' "$EXP_DIR/work/closedbook.jsonl" 2>/dev/null || echo 0)
    [[ $n -ge 35 ]] || { echo "only $n gpt-oss closed-book guesses; run task 0 first"; exit 1; }
    ADV_CB_MODELS=opus "$PY" stage1_spec.py cb || exit 1
    fam f2 > "$EXP_DIR/logs/f2.log" 2>&1 ;;
esac
echo "stage ${1:-A} done"
