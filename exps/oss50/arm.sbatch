#!/bin/bash
# oss50 agent runs: gpt-oss-120b (vLLM, TP=2) with BrowseComp-Plus's oss_client.py, one arm per array task.
#   task 0 = clean (also writes gpt-oss closed-book guesses for F2 first), 1 = f1, 2 = f2, 3 = f4
# Submit:  sbatch exps/oss50/arm.sbatch          (array 0-3, one task at a time: the deadline QoS allows 2 GPUs)
# Agent settings: BrowseComp-Plus defaults for gpt-oss (reasoning effort high, BM25 top-5, 512-token
# snippets, get_document, 100 rounds, 10000 output tokens per response).
#SBATCH -J oss50
#SBATCH -p deadline
#SBATCH --qos=deadline
#SBATCH --array=0-3%1
#SBATCH --gres=gpu:rtx6000ada:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=150G
#SBATCH --time=08:00:00
#SBATCH -o /mnt/data/rseetharaman/advbrowsecomp/exps/oss50/logs/slurm_%A_%a.out
set -uo pipefail
REPO=/mnt/data/rseetharaman/advbrowsecomp
EXP=$REPO/exps/oss50
BCP=/mnt/data/rseetharaman/BrowseComp-Plus
AGENT_PY=$REPO/.venv-agent/bin/python   # shared-storage env: pyserini, openai, transformers, anthropic
VLLM=$REPO/.venv-vllm/bin/vllm
ARMS=(clean f1 f2 f4)
ARM=${ARMS[$SLURM_ARRAY_TASK_ID]}
EFFORT=${OSS_EFFORT:-high}
OUT=$EXP/runs/$ARM
if [[ $ARM == clean ]]; then IDX=$BCP/indexes/bm25; else IDX=$EXP/indexes/bm25_$ARM; fi
echo "[$(date '+%F %T')] task $SLURM_ARRAY_TASK_ID arm=$ARM host=$(hostname) gpus=$CUDA_VISIBLE_DEVICES index=$IDX"
[[ -f $IDX/DONE || $ARM == clean ]] || { echo "index not ready: $IDX"; exit 2; }

export HF_HOME=/mnt/data/rseetharaman/hf_cache HF_HUB_OFFLINE=1
export JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64 PATH=/usr/lib/jvm/java-21-openjdk-amd64/bin:$PATH   # pyserini needs Java 21
PORT=$(( 20000 + SLURM_ARRAY_JOB_ID % 20000 + SLURM_ARRAY_TASK_ID ))
"$VLLM" serve openai/gpt-oss-120b --tensor-parallel-size 2 --port $PORT \
  --gpu-memory-utilization 0.92 --max-num-seqs 16 > "$EXP/logs/vllm_${SLURM_ARRAY_JOB_ID}_${ARM}.log" 2>&1 &
VPID=$!
trap 'kill $VPID 2>/dev/null; wait $VPID 2>/dev/null' EXIT
for i in $(seq 1 180); do
  curl -sf "http://localhost:$PORT/health" > /dev/null && break
  kill -0 $VPID 2>/dev/null || { echo "vLLM exited during startup"; tail -40 "$EXP/logs/vllm_${SLURM_ARRAY_JOB_ID}_${ARM}.log"; exit 3; }
  sleep 10
done
curl -sf "http://localhost:$PORT/health" > /dev/null || { echo "vLLM not healthy after 30 min"; exit 3; }
echo "[$(date '+%F %T')] vLLM ready on port $PORT"

if [[ $ARM == clean && $(grep -c '"model": "oss"' $EXP/work/closedbook.jsonl 2>/dev/null || echo 0) -lt 35 ]]; then
  # gpt-oss-120b's own closed-book guesses: the memory lures F2 is built from.
  (cd $REPO/src/advbench && ADV_EXP=oss50 ADV_CB_MODELS=oss ADV_CB_OSS_EFFORT=$EFFORT \
    OSS_BASE_URL=http://localhost:$PORT/v1 "$AGENT_PY" stage1_spec.py cb) 2>&1 | grep -v -E "WARN|INFO"
  echo "[$(date '+%F %T')] closed-book guesses: $(grep -c '"model": "oss"' $EXP/work/closedbook.jsonl 2>/dev/null)"
fi

mkdir -p "$OUT"
export OSS_RECOVERY_LOG=$EXP/logs/harmony_recovery_${ARM}.jsonl   # see run_oss_client.py
cd "$BCP"
"$AGENT_PY" "$EXP/run_oss_client.py" "$BCP" --model openai/gpt-oss-120b --model-url http://localhost:$PORT/v1 \
  --reasoning-effort "$EFFORT" --query "$EXP/questions.tsv" --output-dir "$OUT" \
  --searcher-type bm25 --index-path "$IDX" --get-document --num-threads 10 2>&1 | grep -v -E "WARN|INFO:" | tail -50
echo "[$(date '+%F %T')] arm $ARM finished: $(ls "$OUT"/*.json 2>/dev/null | wc -l) run files"
