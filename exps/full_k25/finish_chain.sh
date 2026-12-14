#!/bin/bash
# Waits for the Tongyi clean, gpt-oss adv and Tongyi adv arrays, then judges every kind/arm with gpt-4.1
# (BrowseComp-Plus evaluate_with_openai.py; already-judged questions are skipped) and runs analyze.py.
E=/mnt/data/rseetharaman/advbrowsecomp/exps/full_k25
BCP=/mnt/data/rseetharaman/BrowseComp-Plus
while squeue -h -j 34137,34206,34207 2>/dev/null | grep -q .; do sleep 120; done
echo "[$(date '+%F %T')] all arrays finished"
sacct -X -j 34137,34206,34207 -o JobID%14,JobName%13,State,Elapsed
set -a; . /mnt/data/rseetharaman/Question-s-Gambit/.env; set +a
cd $BCP
for k in oss tongyi; do for a in clean adv; do
  n=$(ls $E/runs/$k/$a/*.json 2>/dev/null | wc -l)
  echo "[$(date '+%F %T')] judging $k/$a ($n runs)"
  .venv/bin/python scripts_evaluation/evaluate_with_openai.py --input_dir $E/runs/$k/$a --eval_dir $E/evals/$k/$a \
    > $E/logs/judge_${k}_${a}.log 2>&1
  tail -c 1500 $E/logs/judge_${k}_${a}.log | tr '\r' '\n' | grep -E "Accuracy"
done; done
python3 $E/analyze.py > $E/results_summary.txt 2>&1
cat $E/results_summary.txt
echo "[$(date '+%F %T')] finish chain done"
