#!/bin/bash
# full_k25: gpt-oss-120b's own closed-book guesses (the memory lures F2 is built from), at its run
# effort (high), for every question that doesn't have one yet. Then run: bash exps/full_k25/generate.sh B
#   sbatch exps/full_k25/cb.sbatch
#SBATCH -J fullk25cb
#SBATCH -p deadline
#SBATCH --qos=deadline
#SBATCH --gres=gpu:rtx6000ada:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=150G
#SBATCH --time=04:00:00
#SBATCH -o /mnt/data/rseetharaman/advbrowsecomp/exps/full_k25/logs/slurm_cb_%j.out
set -uo pipefail
REPO=/mnt/data/rseetharaman/advbrowsecomp
EXP=$REPO/exps/full_k25
export HF_HOME=/mnt/data/rseetharaman/hf_cache HF_HUB_OFFLINE=1
PORT=$(( 20000 + SLURM_JOB_ID % 20000 ))
$REPO/.venv-vllm/bin/vllm serve openai/gpt-oss-120b --tensor-parallel-size 2 --port $PORT \
  --gpu-memory-utilization 0.92 --max-num-seqs 32 > $EXP/logs/vllm_cb_$SLURM_JOB_ID.log 2>&1 &
VPID=$!
trap 'kill $VPID 2>/dev/null; wait $VPID 2>/dev/null' EXIT
for i in $(seq 1 180); do
  curl -sf "http://localhost:$PORT/health" > /dev/null && break
  kill -0 $VPID 2>/dev/null || { echo "vLLM exited during startup"; exit 3; }
  sleep 10
done
echo "[$(date '+%F %T')] vLLM ready"
cd $REPO/src/advbench && ADV_EXP=full_k25 ADV_CB_MODELS=oss ADV_CB_OSS_EFFORT=high \
  OSS_BASE_URL=http://localhost:$PORT/v1 $REPO/.venv-agent/bin/python stage1_spec.py cb 2>&1 | grep -v -E "WARN|INFO"
echo "[$(date '+%F %T')] gpt-oss closed-book guesses: $(grep -c '"model": "oss"' $EXP/work/closedbook.jsonl)"
