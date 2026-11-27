#!/bin/bash
# v9 notes (v6 + touch notes + every removed object + repeat counts, notes_vlm/touch.py) on the 26 Long tasks, GPU 7 only:
# build notes from the cached v3 captions -> merge -> train pi05_long_v9 with the v6 recipe (90k schedule, stopped at 45k)
# -> 26-task eval at 45k (50 episodes, CPU physics, same settings as v6), 6 groups on GPU 7.
cd /data/workspaces/mikasa/research
export PROC_TITLE="python main.py" PYTHONPATH=/data/workspaces/mikasa/research/tools/ph${PYTHONPATH:+:$PYTHONPATH}
export HF_DATASETS_CACHE=/data/workspaces/mikasa/cache/hf_datasets
P=/data/workspaces/mikasa/envs/lr/bin/python; LT=/data/workspaces/mikasa/envs/lr/bin/lerobot-train
M=/data/workspaces/mikasa/data_mikasa_robo; N=pi05_long_v9
COMMON="--policy.type=pi05 --policy.pretrained_path=lerobot/pi05_base --policy.dtype=bfloat16 --policy.gradient_checkpointing=true --policy.chunk_size=10 --policy.n_action_steps=5 --policy.tokenizer_max_length=320 --policy.push_to_hub=false --log_freq=100 --num_workers=6 --wandb.enable=false"
TASKS="$(seq 50 72) 82 83 84"
echo "build $(date)"
for t in $TASKS; do
  name=$(python3 -c "import json;print(json.load(open('$M/mm/t$t/meta.json'))['task'])")
  [ -f $M/notes/t${t}_v9/meta/info.json ] && continue
  (cd notes_vlm; CUDA_VISIBLE_DEVICES=7 $P -W ignore build_ds.py $t $M/data_lerobot/$name $M/notes/t${t}_v9 9 2>&1 | grep -v -i "warn\|kwargs\|Loading" | sed "s/^/t$t /")
done
[ -f $M/notes/long_v9/meta/info.json ] || $P -W ignore tools/merge_ds.py $M/notes/long_v9 $(for t in $TASKS; do echo $M/notes/t${t}_v9; done) > logs/merge_long_v9.log 2>&1 || { echo "merge failed"; exit 1; }
[ -n "$BUILD_ONLY" ] && exit 0
echo "train $(date)"
CUDA_VISIBLE_DEVICES=7 setsid $LT --dataset.repo_id=local/$N --dataset.root=$M/notes/long_v9 $COMMON --steps=90000 --save_freq=15000 --batch_size=16 --output_dir=runs/lr/$N > runs/lr/$N.log 2>&1 &
TP=$!; C=runs/lr/$N/checkpoints/045000/pretrained_model/model.safetensors
until [ -f $C ] || ! kill -0 $TP 2>/dev/null; do sleep 60; done
sleep 120; kill -- -$TP 2>/dev/null; sleep 30; kill -9 -- -$TP 2>/dev/null
[ -f $C ] || { echo "training stopped before 45k $(date)"; exit 1; }
echo "eval $(date)"
tools/eval_spread.sh $N 045000 1 9 $N 7 6
echo "V9_DONE $(date)"
