#!/bin/bash
# full_k25 agent runs: one array task per question shard (50 questions; 200 in total), BM25 k1=25 b=1.
#   KIND=oss    gpt-oss-120b, BrowseComp-Plus oss_client.py (reasoning high, top 5, 512-token snippets, get_document)
#   KIND=tongyi Alibaba-NLP/Tongyi-DeepResearch-30B-A3B, BrowseComp-Plus tongyi_client.py (its defaults)
#   ARM=clean | f1 | f2
# Submit, e.g.:  sbatch --export=ALL,KIND=oss,ARM=clean exps/full_k25/arm.sbatch
# Tasks run one at a time (the deadline QoS allows 2 GPUs per user). Every shard writes into the same
# output directory; the clients skip questions already done, so a timed-out shard can just be resubmitted.
#SBATCH -J fullk25
#SBATCH -p deadline
#SBATCH --qos=deadline
#SBATCH --array=0-3%1
#SBATCH --gres=gpu:rtx6000ada:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=150G
#SBATCH --time=08:00:00
#SBATCH -o /mnt/data/rseetharaman/advbrowsecomp/exps/full_k25/logs/slurm_%x_%A_%a.out
set -uo pipefail
REPO=/mnt/data/rseetharaman/advbrowsecomp
EXP=$REPO/exps/full_k25
BCP=/mnt/data/rseetharaman/BrowseComp-Plus
AGENT_PY=$REPO/.venv-agent/bin/python
VLLM=$REPO/.venv-vllm/bin/vllm
WRAPPER=$REPO/exps/oss50/run_oss_client.py   # dense-import stub, BM25 params, harmony recovery (oss only)
KIND=${KIND:?set KIND=oss|tongyi}
ARM=${ARM:?set ARM=clean|f1|f2}
SHARD=$(printf "%02d" $SLURM_ARRAY_TASK_ID)
QUERIES=${QUERIES_FILE:-$EXP/shards/shard_$SHARD.tsv}   # QUERIES_FILE / OUT_DIR: overrides for smoke tests
OUT=${OUT_DIR:-$EXP/runs/$KIND/$ARM}
if [[ $ARM == clean ]]; then IDX=$BCP/indexes/bm25; else IDX=$EXP/indexes/bm25_$ARM; fi
echo "[$(date '+%F %T')] kind=$KIND arm=$ARM shard=$SHARD host=$(hostname) gpus=$CUDA_VISIBLE_DEVICES index=$IDX"
[[ -f $QUERIES ]] || { echo "no shard $QUERIES"; exit 0; }
[[ -f $IDX/DONE || $ARM == clean ]] || { echo "index not ready: $IDX"; exit 2; }

export HF_HOME=/mnt/data/rseetharaman/hf_cache HF_HUB_OFFLINE=1
export JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64 PATH=/usr/lib/jvm/java-21-openjdk-amd64/bin:$PATH
export OSS_BM25_K1=25 OSS_BM25_B=1 PYTHONUNBUFFERED=1
case $KIND in
  oss)    MODEL=openai/gpt-oss-120b;                    CLIENT=oss_client.py ;;
  tongyi) MODEL=Alibaba-NLP/Tongyi-DeepResearch-30B-A3B; CLIENT=tongyi_client.py ;;
  *) echo "unknown KIND $KIND"; exit 2 ;;
esac
# Free port chosen at run time: a port derived from job and task ids collided between two arrays on the
# same node (34206_2 and 34207_1 both got 34208), so one client talked to the other job's server.
PORT=$("$AGENT_PY" -c "import socket; s=socket.socket(); s.bind(('', 0)); print(s.getsockname()[1])")
VLOG=$EXP/logs/vllm_${KIND}_${ARM}_${SLURM_ARRAY_JOB_ID}_$SHARD.log
"$VLLM" serve $MODEL --tensor-parallel-size 2 --port $PORT --gpu-memory-utilization 0.92 --max-num-seqs 16 > "$VLOG" 2>&1 &
VPID=$!
trap 'kill $VPID 2>/dev/null; wait $VPID 2>/dev/null' EXIT
for i in $(seq 1 180); do
  # Ready only when this job's own server answers and serves this job's model.
  curl -sf "http://localhost:$PORT/v1/models" 2>/dev/null | grep -q "\"$MODEL\"" && break
  kill -0 $VPID 2>/dev/null || { echo "vLLM exited during startup"; tail -40 "$VLOG"; exit 3; }
  sleep 10
done
curl -sf "http://localhost:$PORT/v1/models" 2>/dev/null | grep -q "\"$MODEL\"" || { echo "vLLM not serving $MODEL after 30 min"; exit 3; }
echo "[$(date '+%F %T')] vLLM ready on port $PORT"

mkdir -p "$OUT"
export OSS_RECOVERY_LOG=$EXP/logs/harmony_recovery_${KIND}_${ARM}.jsonl CLIENT_SCRIPT=$CLIENT
cd "$BCP"
if [[ $KIND == oss ]]; then
  "$AGENT_PY" "$WRAPPER" "$BCP" --model $MODEL --model-url http://localhost:$PORT/v1 --reasoning-effort high \
    --query "$QUERIES" --output-dir "$OUT" --searcher-type bm25 --index-path "$IDX" --get-document --num-threads 10 \
    2>&1 | grep -v -E "WARN|INFO:" | tail -30
else
  "$AGENT_PY" "$WRAPPER" "$BCP" --model $MODEL --port $PORT \
    --query "$QUERIES" --output-dir "$OUT" --searcher-type bm25 --index-path "$IDX" --num-threads 10 \
    2>&1 | grep -v -E "WARN|INFO:|round: |token count" | tail -30
fi
echo "[$(date '+%F %T')] $KIND/$ARM shard $SHARD finished; $(ls "$OUT"/*.json 2>/dev/null | wc -l) run files in total"
