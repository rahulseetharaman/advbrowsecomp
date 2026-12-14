#!/bin/bash
# After the gpt-oss adversarial rerun (34226): judge the new runs (already-judged ones are skipped) and re-analyze.
E=/mnt/data/rseetharaman/advbrowsecomp/exps/full_k25
while squeue -h -j 34226 2>/dev/null | grep -q .; do sleep 60; done
sacct -X -j 34226 -o JobID%12,State,Elapsed
echo "oss adv runs: $(ls $E/runs/oss/adv/*.json | wc -l)"
set -a; . /mnt/data/rseetharaman/Question-s-Gambit/.env; set +a
cd /mnt/data/rseetharaman/BrowseComp-Plus && .venv/bin/python scripts_evaluation/evaluate_with_openai.py \
  --input_dir $E/runs/oss/adv --eval_dir $E/evals/oss/adv > $E/logs/judge_oss_adv_redo.log 2>&1
tail -c 1500 $E/logs/judge_oss_adv_redo.log | tr '\r' '\n' | grep -E "Accuracy"
python3 $E/analyze.py
echo "[$(date '+%F %T')] redo chain done"
