"""Privileged-state demos (tools/collect_priv.py, batched npz) of Long task TID -> LeRobot v3 dataset with the
released instruction (data_mikasa_robo/data_priv/tTID) and decoded arrays in mm/t(100+TID) (top, wrist, state,
action, ep_start, ep_len, meta.json, like prep_data.py) plus priv.npz: every priv_env_* array concatenated over
episodes (frame-aligned with state.npy) and the episode seeds.
usage: conv_priv.py TID [N]
"""
import glob, json, os, re, shutil, sys
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

tid = int(sys.argv[1])
D = "/data/workspaces/mikasa/data_mikasa_robo"
instr = json.load(open(f"{D}/mm/t{tid}/meta.json"))["instruction"]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 250     # first N episodes, taken round-robin over the collection shards
files = sorted(glob.glob(f"{D}/priv/t{tid}/s*/data_npz/_batched/*/train_data_*.npz"),
               key=lambda f: (int(re.findall(r"_(\d+)\.npz", f)[0]), f))[:N]
out, mm = f"{D}/data_priv/t{tid}", f"{D}/mm/t{100 + tid}"
img = {"dtype": "video", "shape": [128, 128, 3], "names": ["height", "width", "channel"]}
feats = {"observation.images.top": img, "observation.images.wrist": dict(img),
         "observation.state": {"dtype": "float32", "shape": [7], "names": None},
         "action": {"dtype": "float32", "shape": [7], "names": None}}
shutil.rmtree(out, ignore_errors=True); shutil.rmtree(mm, ignore_errors=True); os.makedirs(mm)
ds = LeRobotDataset.create(repo_id=f"local/priv_t{tid}", fps=10, features=feats, root=out, robot_type="mikasa_robo")
top, wrist, st, ac, lens, seeds, priv = [], [], [], [], [], [], {}
for f in files:
    d = np.load(f)
    T = int(d["episode_length"])
    for t in range(T):
        ds.add_frame({"observation.images.top": d["rgb"][t, ..., :3], "observation.images.wrist": d["rgb"][t, ..., 3:],
                      "observation.state": d["proprio"][t], "action": d["action"][t], "task": instr})
    ds.save_episode()
    top.append(d["rgb"][:T, ..., :3]); wrist.append(d["rgb"][:T, ..., 3:]); st.append(d["proprio"][:T]); ac.append(d["action"][:T])
    lens.append(T); seeds.append(int(d["episode_seed"]))
    keys = [k for k in d.files if k.startswith("priv_")] if not priv else list(priv)
    for k in keys:
        priv.setdefault(k, []).append(d[k][:T] if k in d.files else np.full((T, priv[k][0].shape[1]), np.nan, np.float32))
ds.finalize()
lens = np.array(lens)
np.save(f"{mm}/top.npy", np.concatenate(top)); np.save(f"{mm}/wrist.npy", np.concatenate(wrist))
np.save(f"{mm}/state.npy", np.concatenate(st)); np.save(f"{mm}/action.npy", np.concatenate(ac))
np.save(f"{mm}/ep_start.npy", np.concatenate([[0], np.cumsum(lens)[:-1]])); np.save(f"{mm}/ep_len.npy", lens)
np.save(f"{mm}/ep_task.npy", np.zeros(len(lens), np.int64))
np.savez(f"{mm}/priv.npz", seeds=np.array(seeds), **{k: np.concatenate(v) for k, v in priv.items()})
src = json.load(open(f"{D}/mm/t{tid}/meta.json"))
json.dump({"task": f"priv_{src['task']}", "env_id": src["env_id"], "instruction": instr, "tasks": [instr],
           "n": int(lens.sum()), "episodes": int(len(lens))}, open(f"{mm}/meta.json", "w"), indent=1)
json.dump({"env_id": src["env_id"], "num_episodes": int(len(lens)), "episode_lengths": lens.tolist(), "seeds": seeds},
          open(f"{out}/source_rlds_metadata.json", "w"), indent=1)
print(tid, src["env_id"], "episodes", len(lens), "frames", int(lens.sum()), "mean len", lens.mean(), flush=True)
