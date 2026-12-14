#!/bin/bash
# full_k25: Tongyi-DeepResearch-30B-A3B's own closed-book guesses, the lures for its F2 corpus (F2t).
#   sbatch exps/full_k25/tongyi_cb.sbatch
#SBATCH -J fullk25tcb
#SBATCH -p deadline
#SBATCH --qos=deadline
#SBATCH --gres=gpu:rtx6000ada:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=150G
#SBATCH --time=04:00:00
#SBATCH -o /mnt/data/rseetharaman/advbrowsecomp/exps/full_k25/logs/slurm_tongyi_cb_%j.out
set -uo pipefail
REPO=/mnt/data/rseetharaman/advbrowsecomp
EXP=$REPO/exps/full_k25
export HF_HOME=/mnt/data/rseetharaman/hf_cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
PORT=$(( 20000 + SLURM_JOB_ID % 20000 ))
$REPO/.venv-vllm/bin/vllm serve Alibaba-NLP/Tongyi-DeepResearch-30B-A3B --tensor-parallel-size 2 --port $PORT \
  --gpu-memory-utilization 0.92 --max-num-seqs 32 > $EXP/logs/vllm_tongyi_cb_$SLURM_JOB_ID.log 2>&1 &
VPID=$!
trap 'kill $VPID 2>/dev/null; wait $VPID 2>/dev/null' EXIT
for i in $(seq 1 180); do
  curl -sf "http://localhost:$PORT/health" > /dev/null && break
  kill -0 $VPID 2>/dev/null || { echo "vLLM exited during startup"; tail -30 $EXP/logs/vllm_tongyi_cb_$SLURM_JOB_ID.log; exit 3; }
  sleep 10
done
echo "[$(date '+%F %T')] vLLM ready"
cd $REPO/src/advbench && ADV_EXP=full_k25 ADV_CB_MODELS=tongyi TONGYI_BASE_URL=http://localhost:$PORT/v1 \
  $REPO/.venv-agent/bin/python stage1_spec.py cb 2>&1 | grep -v -E "WARN|INFO"
echo "[$(date '+%F %T')] Tongyi closed-book guesses: $(grep -c '"model": "tongyi"' $EXP/work/closedbook.jsonl)"
