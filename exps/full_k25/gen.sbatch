#!/bin/bash
# full_k25 attack generation with gpt-oss-120b (no API models), on the GPU node.
# Stages, each resumable (re-running skips finished questions):
#   specs -> agent-style queries -> F1 (write, contrast fix, gate)
#   -> F2  with gpt-oss-120b's own closed-book guesses as lures (for the gpt-oss runs)
#   -> F2t with Tongyi-DeepResearch's own closed-book guesses as lures (for the Tongyi runs; needs tongyi_cb.sbatch)
# Every step uses the effort the code requests per call (high for page writing and the gate oracle).
# Pages are rank-checked with BM25 k1=25, b=1 and style-grounded (2 real pages per prompt).
#   sbatch exps/full_k25/gen.sbatch        (resubmit if it hits the time limit)
#SBATCH -J fullk25gen
#SBATCH -p deadline
#SBATCH --qos=deadline
#SBATCH --gres=gpu:rtx6000ada:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=150G
#SBATCH --time=08:00:00
#SBATCH -o /mnt/data/rseetharaman/advbrowsecomp/exps/full_k25/logs/slurm_gen_%j.out
set -uo pipefail
REPO=/mnt/data/rseetharaman/advbrowsecomp
EXP=$REPO/exps/full_k25
PY=$REPO/.venv-agent/bin/python
export HF_HOME=/mnt/data/rseetharaman/hf_cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64 PATH=/usr/lib/jvm/java-21-openjdk-amd64/bin:$PATH
export _JAVA_OPTIONS="-Xmx24g"
PORT=$(( 20000 + SLURM_JOB_ID % 20000 ))
$REPO/.venv-vllm/bin/vllm serve openai/gpt-oss-120b --tensor-parallel-size 2 --port $PORT \
  --gpu-memory-utilization 0.92 --max-num-seqs 32 > $EXP/logs/vllm_gen_$SLURM_JOB_ID.log 2>&1 &
VPID=$!
trap 'kill $VPID 2>/dev/null; wait $VPID 2>/dev/null' EXIT
for i in $(seq 1 180); do
  curl -sf "http://localhost:$PORT/health" > /dev/null && break
  kill -0 $VPID 2>/dev/null || { echo "vLLM exited during startup"; tail -30 $EXP/logs/vllm_gen_$SLURM_JOB_ID.log; exit 3; }
  sleep 10
done
echo "[$(date '+%F %T')] vLLM ready"

export ADV_EXP=full_k25 ADV_MODEL=oss OSS_BASE_URL=http://localhost:$PORT/v1
export ADV_BM25_K1=25 ADV_BM25_B=1 ADV_STYLE_GROUNDING=1 ADV_STYLE_N=2 ADV_STYLE_CHARS=2500
cd $REPO/src/advbench
run() { echo "[$(date '+%F %T')] $*"; "$PY" "$@" 2>&1 | grep -v -E "WARN|INFO|SyntaxWarning|read_csv|Picked up"; }
fam() { run gen_$1.py; run fix_contrast.py ${2:-$1}; run gate.py ${2:-$1}; }

run stage1_spec.py spec
run gen_queries.py
fam f1
ADV_F2_FAMILY=f2 ADV_LURE_MODELS=oss fam f2 f2
n=$(grep -c '"model": "tongyi"' $EXP/work/closedbook.jsonl 2>/dev/null || echo 0)
if [[ $n -ge 150 ]]; then
  ADV_F2_FAMILY=f2t ADV_LURE_MODELS=tongyi fam f2 f2t
else
  echo "skipping F2t: only $n Tongyi closed-book guesses (run tongyi_cb.sbatch, then resubmit)"
fi
echo "[$(date '+%F %T')] generation job done"
for f in f1 f2 f2t; do [[ -f $EXP/work/${f}_gate.jsonl ]] && echo "$f gated questions: $(wc -l < $EXP/work/${f}_gate.jsonl)"; done

# Indexes for the agent arrays (base corpus + one family's passed pages), only for families gated on
# at least 150 of the 200 questions; the arrays check for each index's DONE marker.
kill $VPID 2>/dev/null; wait $VPID 2>/dev/null
for f in f1 f2 f2t; do
  n=$(wc -l < $EXP/work/${f}_gate.jsonl 2>/dev/null || echo 0)
  if [[ $n -ge 150 ]]; then PY=$PY bash $EXP/build_indexes.sh $f; else echo "not indexing $f: $n gated questions"; fi
done
echo "[$(date '+%F %T')] indexes done"
