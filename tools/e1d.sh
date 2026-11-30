#!/bin/bash
# E1 restart: the wrist videos of data_priv/t62 and t65 were corrupt (encoded under CPU load ~480; all p17 runs died
# at step 5517). Re-convert both, rebuild oracle notes, re-merge, decode-check every video, then 2 seeds x 3 conditions.
cd /data/workspaces/mikasa/research
export PROC_TITLE="python main.py" PYTHONPATH=/data/workspaces/mikasa/research/tools/ph${PYTHONPATH:+:$PYTHONPATH}
export HF_DATASETS_CACHE=/data/workspaces/mikasa/cache/hf_datasets
P=/data/workspaces/mikasa/envs/lr/bin/python; M=/data/workspaces/mikasa/data_mikasa_robo
TASKS="59 60 61 62 63 64 65 66 67 68 69 70 71 72 82 83 84"
for t in 62 65; do
  ( $P -W ignore tools/conv_priv.py $t 125 2>&1 | grep -v -i "warn\|moov" | tail -1
    for v in log state; do (cd notes_vlm; $P -W ignore build_oracle.py $t $v $M/notes/o${t}_$v | tail -1 | cut -c1-120); done ) &
done; wait
rm -rf $M/notes/p17_base $M/notes/p17_log $M/notes/p17_state
$P -W ignore tools/merge_ds.py $M/notes/p17_base $(for t in $TASKS; do echo $M/data_priv/t$t; done) > logs/merge_p17_base.log 2>&1 || { echo "merge failed"; exit 1; }
for v in log state; do
  $P -W ignore tools/merge_ds.py $M/notes/p17_$v $(for t in $TASKS; do echo $M/notes/o${t}_$v; done) > logs/merge_p17_$v.log 2>&1 || { echo "merge failed"; exit 1; }
done
bad=$(find -L $M/notes/p17_base/videos $M/notes/p17_log/videos $M/notes/p17_state/videos -name "*.mp4" | xargs -P 32 -n1 $P tools/vcheck.py 2>&1 | grep -v "^OK")
[ -n "$bad" ] && { echo "bad videos: $bad"; exit 1; }
echo "videos ok, train $(date)"
g=0
for s in 1 2; do for v in state base log; do
  n=pi05_p17_${v}_s$s; ov=$v; [ $v = base ] && ov=""; echo 3 > logs/ng_${n}_045000
  TASKS="$TASKS" ORACLE_V="$ov" tools/seedrun.sh $n p17_$v 0 0 $g $s --policy.tokenizer_max_length=320 > logs/seed_$n.log 2>&1 &
  g=$((g + 1)); [ $g = 3 ] && g=5
done; done
wait
echo "E1_DONE $(date)"
