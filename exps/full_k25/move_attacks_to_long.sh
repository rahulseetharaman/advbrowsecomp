#!/bin/bash
# Waits for generate_opus.sh to submit the four attack arrays, then moves them (still pending) to the long
# partition/QoS, unthrottled and at 8 CPUs per task, so shards run in parallel as GPUs on artemis allow.
F=/mnt/data/rseetharaman/advbrowsecomp/exps/full_k25/JOBIDS_200
until grep -q "tongyi_f2=" "$F" 2>/dev/null; do sleep 60; done
line=$(grep "tongyi_f2=" "$F" | tail -1)
for key in oss_f1 oss_f2 tongyi_f1 tongyi_f2; do
  id=$(echo "$line" | grep -oE "$key=[0-9]+" | cut -d= -f2)
  [[ -n $id ]] || { echo "no $key in: $line"; continue; }
  scontrol update JobId=$id Partition=long QOS=long ArrayTaskThrottle=0 NumCPUs=8 MinCPUsNode=8 \
    && echo "[$(date '+%F %T')] moved $key ($id) to long, unthrottled, 8 CPUs"
done
squeue -u rseetharaman -o "%.16i %.13j %.9P %.4t %.5C %R"
