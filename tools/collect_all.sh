#!/bin/bash
# Privileged-state demonstrations (tools/collect_priv.py) for the 17 Long tasks that need more than one cue.
# Planner attempts contend for the GPU driver when many run at once (34 processes: 2 episodes/min; 8: ~4/min), so
# jobs of 32 episodes (task x shard, seeds S00000+) run from a queue with at most P at a time; 4 shards = 128/task.
cd /data/workspaces/mikasa/MIKASA-Robo
export PROC_TITLE="python main.py" PYTHONPATH=/data/workspaces/mikasa/research/tools/ph:/data/workspaces/mikasa/MIKASA-Robo
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1
O=/data/workspaces/mikasa/data_mikasa_robo/priv; mkdir -p $O
job() {  # TID SHARD GPU
  e=$(python3 -c "import json;print(json.load(open('/data/workspaces/mikasa/data_mikasa_robo/mm/t$1/meta.json'))['env_id'])")
  CUDA_VISIBLE_DEVICES=$3 .venv/bin/python -W ignore /data/workspaces/mikasa/research/tools/collect_priv.py $e $O/t$1/s$2 ${PER:-32} ${2}00000 >> $O/t$1_s$2.log 2>&1
}
export -f job; export O
i=0
for s in 1 2 3 4; do for t in 64 67 61 72 84 63 66 60 71 83 62 65 59 70 82 68 69; do echo "$t $s $((i % 8))"; i=$((i + 1)); done; done |
  xargs -P ${P:-10} -L 1 bash -c 'job $0 $1 $2'
echo "COLLECT_DONE $(date)"
