"""Collect demonstrations with the benchmark's own motion-planning collector, also saving privileged per-step state.

Each saved episode (batched npz from the official collector: rgb, proprio, action, ..., episode_seed) gets extra
arrays: priv_oracle (env oracle_info, e.g. the cue colours / cup / blink target) and priv_<key> for every small
entry of the step info dict (touch counts, press counts, ...), aligned with the observations (value after step t is
stored at t, so priv_x[t] is what has happened up to and including action t).
usage: collect_priv.py ENV_ID OUT_DIR N START_SEED
"""
import sys

import gymnasium as gym
import numpy as np

sys.path.insert(0, "/data/workspaces/mikasa/MIKASA-Robo")
from mikasa_robo_suite.vla.dataset_collectors import get_mikasa_robo_datasets_motion_planning as C  # noqa: E402


def _np(x):
    try:
        return np.asarray(x.detach().cpu() if hasattr(x, "detach") else x)
    except Exception:  # noqa: BLE001
        return None


class Recorder(gym.Wrapper):
    def reset(self, **kw):
        self.steps = []
        return self.env.reset(**kw)

    def step(self, action):
        out = self.env.step(action)
        rec, u = {}, self.env.unwrapped
        o = _np(getattr(u, "oracle_info", None))
        if o is not None and o.dtype.kind in "biuf":
            rec["oracle"] = o.reshape(-1).astype(np.float32)
        for k, v in (out[4] if isinstance(out[4], dict) else {}).items():
            a = _np(v)
            if a is not None and a.dtype.kind in "biuf" and a.size <= 16:
                rec[k] = a.reshape(-1).astype(np.float32)
        for k, v in vars(u).items():  # small numeric tensors of the env (touched cubes, press counts, cup, ...)
            if hasattr(v, "detach") and v.numel() <= 64 and not v.is_floating_point() or (
                    hasattr(v, "detach") and v.numel() <= 8 and k.startswith(("timer", "elapsed", "lamp", "phase"))):
                rec["env_" + k] = v.detach().cpu().numpy().reshape(-1).astype(np.float32)
        self.steps.append(rec)
        return out


_create, _rollout = C._create_pd_ee_rollout_env, C._rollout_pd_ee_episode


def create(env_id):
    env, cont = _create(env_id)
    return Recorder(env), cont


def rollout(env, **kw):
    ep = _rollout(env, **kw)
    if ep is None:
        return None
    T = int(ep["episode_length"])
    keys = set.intersection(*[set(s) for s in env.steps[:T]]) if T else set()
    for k in keys:
        try:
            ep[f"priv_{k}"] = np.stack([env.steps[t][k] for t in range(T)])
        except ValueError:
            pass
    return ep


C._create_pd_ee_rollout_env, C._rollout_pd_ee_episode = create, rollout

if __name__ == "__main__":
    env_id, out, n, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    C._configure_runtime_warning_filters()
    C._maybe_configure_vulkan_icd_env()
    C.collect_batched_motion_planning(env_id=env_id, path_to_save_data=out, num_train_data=n, max_attempts=20 * n,
                                      seed=seed)
