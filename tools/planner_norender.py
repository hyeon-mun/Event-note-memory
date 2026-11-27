"""Run a benchmark motion-planning script without rendering: its env is made with obs_mode='state' and no render
mode (the planner reads the simulator state, never images; physics is unchanged), so a planning attempt does not
need a GPU render context. Images are rendered later by the collector's replay rollout.
usage: planner_norender.py --env-id ENV ... (same arguments as the planner script)
"""
import runpy, sys

import gymnasium as gym

sys.path.insert(0, "/data/workspaces/mikasa/MIKASA-Robo")
from mikasa_robo_suite.vla.dataset_collectors import get_mikasa_robo_datasets_motion_planning as C  # noqa: E402

_make = gym.make


def make(*a, **k):
    if k.get("obs_mode") == "rgb":
        k["obs_mode"], k["render_mode"] = "state", None
    return _make(*a, **k)


gym.make = make
import baselines.ppo.ppo_memtasks as PM  # noqa: E402

for W in [PM.FlattenRGBDObservationWrapper]:            # pass state observations through (no sensor_data)
    _init, _obs = W.__init__, W.observation

    def init(self, env, *a, _init=_init, **k):
        gym.ObservationWrapper.__init__(self, env) if "sensor_data" not in env.observation_space.spaces else _init(self, env, *a, **k)

    W.__init__ = init
    W.observation = lambda self, o, _obs=_obs: _obs(self, o) if isinstance(o, dict) and "sensor_data" in o else o
script = str(C.planner_script_for_env(sys.argv[sys.argv.index("--env-id") + 1]))
sys.argv[0] = script
runpy.run_path(script, run_name="__main__")
