#!/bin/bash
# One seed of a 26-task Long run with the v6 recipe (90k cosine schedule, stopped at 45k), then the 26-task eval on the same GPU.
# usage: seedrun.sh NAME DATASET NOTES NOTES_V GPU SEED [extra train flags]    e.g. seedrun.sh pi05_long_v6_s2 long_v6 1 6 0 2
cd /data/workspaces/mikasa/research
export PROC_TITLE="python main.py" PYTHONPATH=/data/workspaces/mikasa/research/tools/ph${PYTHONPATH:+:$PYTHONPATH}
export HF_DATASETS_CACHE=/data/workspaces/mikasa/cache/hf_datasets
LT=/data/workspaces/mikasa/envs/lr/bin/lerobot-train; M=/data/workspaces/mikasa/data_mikasa_robo
N=$1; D=$2; NO=$3; V=$4; G=$5; S=$6; shift 6
COMMON="--policy.type=pi05 --policy.pretrained_path=lerobot/pi05_base --policy.dtype=bfloat16 --policy.gradient_checkpointing=true --policy.chunk_size=10 --policy.n_action_steps=5 --policy.push_to_hub=false --log_freq=100 --num_workers=6 --wandb.enable=false"
echo "train $N seed $S gpu $G $(date)"
CUDA_VISIBLE_DEVICES=$G setsid $LT --dataset.repo_id=local/$D --dataset.root=$M/notes/$D $COMMON "$@" --seed=$S --steps=90000 --save_freq=45000 --batch_size=16 --output_dir=runs/lr/$N > runs/lr/$N.log 2>&1 &
TP=$!; C=runs/lr/$N/checkpoints/045000/pretrained_model/model.safetensors
until [ -f $C ] || ! kill -0 $TP 2>/dev/null; do sleep 60; done
sleep 120; kill -- -$TP 2>/dev/null; sleep 30; kill -9 -- -$TP 2>/dev/null
[ -f $C ] || { echo "training stopped before 45k $(date)"; exit 1; }
echo "eval $(date)"
tools/eval_spread.sh $N 045000 $NO $V $N $G 6
echo "SEED_DONE $N $(date)"
