"""LeRobot-v3 copy of the privileged-state demos of task TID (data_priv/tTID, tools/conv_priv.py) whose per-frame
task string is instruction + oracle notes (oracle.py) from the saved env state.
usage: build_oracle.py TID V DST     V = log (event log) | state (compiled next subgoal) | both
"""
import glob, json, os, shutil, sys
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq

from oracle import Oracle, RunMemory, oracle_task

tid, V, dst = int(sys.argv[1]), sys.argv[2], sys.argv[3]
D = "/data/workspaces/mikasa/data_mikasa_robo"
src, mm = f"{D}/data_priv/t{tid}", f"{D}/mm/t{100 + tid}"
meta = json.load(open(f"{mm}/meta.json")); base = meta["instruction"]
st, L = np.load(f"{mm}/ep_start.npy"), np.load(f"{mm}/ep_len.npy")
P = np.load(f"{mm}/priv.npz")
P = {k[9:]: P[k] for k in P.files if k.startswith("priv_env_")}

task_of = {}
def frame_tasks(e, T):
    o, mem, out = Oracle(meta["env_id"]), RunMemory(), []
    for t in range(T):
        i = st[e] + max(t - 1, 0)                       # frame t sees the state after action t-1
        for n, k in o.step(t, {k: v[i] for k, v in P.items()}):
            mem.add(n, k)
        out.append(task_of.setdefault(oracle_task(base, mem, o, V), len(task_of)))
    return np.array(out, np.int64)

shutil.rmtree(dst, ignore_errors=True); os.makedirs(dst)
os.symlink(f"{src}/videos", f"{dst}/videos")
shutil.copytree(f"{src}/meta", f"{dst}/meta")
per_ep = {}
for f in sorted(glob.glob(f"{src}/data/chunk-*/file-*.parquet")):
    t = pq.read_table(f).to_pandas()
    ti = np.zeros(len(t), np.int64)
    for e, idx in t.groupby("episode_index").indices.items():
        fi = t["frame_index"].to_numpy()[idx]
        ft = frame_tasks(int(e), int(fi.max()) + 1)
        ti[idx] = ft[fi]; per_ep[int(e)] = sorted(set(ft.tolist()))
    t["task_index"] = ti
    out = f.replace(src, dst); os.makedirs(os.path.dirname(out), exist_ok=True)
    pq.write_table(pa.Table.from_pandas(t, preserve_index=False, schema=pq.read_schema(f)), out)
tasks = sorted(task_of, key=task_of.get)
pd.DataFrame({"task_index": np.arange(len(tasks))}, index=pd.Index(tasks, name="task")).to_parquet(f"{dst}/meta/tasks.parquet")
for f in glob.glob(f"{dst}/meta/episodes/chunk-*/file-*.parquet"):
    e = pq.read_table(f).to_pandas()
    e["tasks"] = [[tasks[j] for j in per_ep[int(i)]] for i in e["episode_index"]]
    pq.write_table(pa.Table.from_pandas(e, preserve_index=False, schema=pq.read_schema(f)), f)
info = json.load(open(f"{dst}/meta/info.json")); info["total_tasks"] = len(tasks)
json.dump(info, open(f"{dst}/meta/info.json", "w"), indent=4)
print(tid, V, "tasks", len(tasks), "example:", tasks[-1][:300], flush=True)
