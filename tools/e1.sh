#!/bin/bash
# E1 (PLAN_1127.md): is the hard half of MIKASA memory-limited, and does the encoding matter?
# 17 tasks, new privileged demos (125/task) -> one joint pi0.5 per condition: base / oracle-log / oracle-state
# (notes_vlm/oracle.py), v6 recipe (90k schedule stopped at 45k), then 17-task eval with online oracle notes.
cd /data/workspaces/mikasa/research
export PROC_TITLE="python main.py" PYTHONPATH=/data/workspaces/mikasa/research/tools/ph${PYTHONPATH:+:$PYTHONPATH}
export HF_DATASETS_CACHE=/data/workspaces/mikasa/cache/hf_datasets
P=/data/workspaces/mikasa/envs/lr/bin/python; LT=/data/workspaces/mikasa/envs/lr/bin/lerobot-train
M=/data/workspaces/mikasa/data_mikasa_robo; TASKS="59 60 61 62 63 64 65 66 67 68 69 70 71 72 82 83 84"
collectors() { for p in $(pgrep -u $USER python); do case "$(readlink /proc/$p/fd/1 2>/dev/null)" in $M/priv/t${1}_s*.log) echo $p;; esac; done; }
left=" $TASKS "
while [ -n "${left// /}" ]; do
  for t in $left; do
    n=$(find $M/priv/t$t -name 'train_data_*.npz' 2>/dev/null | wc -l)
    [ $n -lt 125 ] && ! grep -q COLLECT_DONE logs/collect_all.log && continue
    sleep 30; kill $(collectors $t) 2>/dev/null; sleep 10      # stop this task's collectors (and their planners)
    echo "t$t: $n episodes $(date)"
    $P -W ignore tools/conv_priv.py $t 125 2>&1 | grep -v -i "warn\|moov" | tail -1
    for v in log state; do (cd notes_vlm; $P -W ignore build_oracle.py $t $v $M/notes/o${t}_$v | tail -1 | cut -c1-200); done
    left=${left/ $t / }
  done
  sleep 120
done
$P -W ignore tools/merge_ds.py $M/notes/p17_base $(for t in $TASKS; do echo $M/data_priv/t$t; done) > logs/merge_p17_base.log 2>&1 || { echo "merge failed"; exit 1; }
for v in log state; do
  $P -W ignore tools/merge_ds.py $M/notes/p17_$v $(for t in $TASKS; do echo $M/notes/o${t}_$v; done) > logs/merge_p17_$v.log 2>&1 || { echo "merge failed"; exit 1; }
done
echo "train $(date)"
COMMON="--policy.type=pi05 --policy.pretrained_path=lerobot/pi05_base --policy.dtype=bfloat16 --policy.gradient_checkpointing=true --policy.chunk_size=10 --policy.n_action_steps=5 --policy.tokenizer_max_length=320 --policy.push_to_hub=false --log_freq=100 --num_workers=6 --wandb.enable=false"
run() {  # NAME DATASET GPU ORACLE_V
  local N=$1 C=runs/lr/$1/checkpoints/045000/pretrained_model/model.safetensors
  CUDA_VISIBLE_DEVICES=$3 setsid $LT --dataset.repo_id=local/$2 --dataset.root=$M/notes/$2 $COMMON --steps=90000 --save_freq=15000 --batch_size=16 --output_dir=runs/lr/$N > runs/lr/$N.log 2>&1 &
  local TP=$!
  until [ -f $C ] || ! kill -0 $TP 2>/dev/null; do sleep 60; done
  sleep 120; kill -- -$TP 2>/dev/null; sleep 30; kill -9 -- -$TP 2>/dev/null
  [ -f $C ] || { echo "$N stopped before 45k $(date)"; return; }
  echo "$N eval $(date)"
  TASKS="$TASKS" ORACLE_V=$4 tools/eval_spread.sh $N 045000 0 0 $N $3 6
  echo "$N done $(date)"
}
run pi05_p17_state p17_state ${G_STATE:-6} state &
run pi05_p17_base p17_base ${G_BASE:-5} "" &
run pi05_p17_log p17_log ${G_LOG:-5} log &
wait
echo "E1_DONE $(date)"
