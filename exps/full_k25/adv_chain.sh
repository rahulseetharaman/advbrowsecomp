#!/bin/bash
# Waits for generate_opus.sh to submit its four per-family arrays, cancels them (replaced by the combined
# design), builds the adv corpus/index (100 questions F1, 100 F2), and submits gpt-oss and Tongyi on it
# to the long partition, unthrottled, 8 CPUs per task.
E=/mnt/data/rseetharaman/advbrowsecomp/exps/full_k25
F=$E/JOBIDS_200
until grep -q "tongyi_f2=" "$F" 2>/dev/null; do sleep 60; done
line=$(grep "tongyi_f2=" "$F" | tail -1)
for key in oss_f1 oss_f2 tongyi_f1 tongyi_f2; do
  id=$(echo "$line" | grep -oE "$key=[0-9]+" | cut -d= -f2); [[ -n $id ]] && scancel $id && echo "cancelled $key ($id)"
done
python3 $E/build_adv.py || exit 1
cd /mnt/data/rseetharaman/advbrowsecomp && bash $E/build_indexes.sh adv || exit 1
ids=""
for k in oss tongyi; do
  J=$(sbatch --parsable -p long --qos=long --cpus-per-task=8 --array=0-3 -J ${k}_adv --export=ALL,KIND=$k,ARM=adv $E/arm.sbatch) && ids="$ids ${k}_adv=$J"
done
echo "[$(date '+%F %T')] submitted:$ids" | tee -a $F
squeue -u rseetharaman -o "%.16i %.13j %.9P %.4t %.5C %R"
