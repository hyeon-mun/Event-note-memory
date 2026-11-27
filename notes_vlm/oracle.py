"""Oracle notes from the simulator's privileged state: what an ideal event detector would write.

The expert of every task acts on a small task variable z_t that the current frame does not show: the cue colours
and which of them were already touched (Bunch/Seq/Chain), the cup that hides the ball after the swaps seen so far
(ShellGame), the blink count and presses so far (BlinkCount), the steps since the lamp turned green
(TimedTransfer). Two encodings of the same information:
  log   - the events themselves, in order (what happened): "Shown: red, blue." "Touched: the red cube." ...
  state - z_t compiled into the next subgoal (the minimal statistic the expert acts on): "Next: touch the blue cube."
Both are built from the same per-step dicts of small integer env tensors (env_state), offline from the arrays saved
by tools/collect_priv.py and online from the running env, so the train and test notes are the same function.
Frame t sees the state after action t-1.
"""
import numpy as np

NAMES = ["red", "lime", "blue", "yellow", "fuchsia", "aqua", "maroon", "orange", "teal"]   # env colour index, v6 words
LAMP = ["red", "green", "blue"]
SLOT = ["left", "middle", "right"]


def env_state(u):
    """small integer tensors of an env (same selection as tools/collect_priv.py), as flat float arrays"""
    out = {}
    for k, v in vars(u).items():
        if hasattr(v, "detach") and v.numel() <= 64 and not v.is_floating_point():
            out[k] = v.detach().cpu().numpy().reshape(-1).astype(np.float32)
    return out


def family(env_id):
    for f in ("BunchOfColors", "SeqOfColors", "ChainOfColors", "ShellGameShuffleTouch", "ShellGameShuffleColorLampTouch",
              "BlinkCount", "TimedTransfer"):
        if env_id.startswith(f):
            return f
    return None


class Oracle:
    """step(t, p) with p = env_state after action t-1 (the reset state for t=0) -> list of (note, key) events at t;
    state_note() -> the current compiled note"""

    def __init__(self, env_id):
        self.f, self.t, self.prev, self.state = family(env_id), 0, None, None

    def step(self, t, p):
        f, ev, q = self.f, [], self.prev
        if t == 0:                                   # nothing has happened before the first frame
            self.done, self.pressed, self.seen, self.pc, self.sub, self.green = [], 0, 0, 0, 0, False
        self.t = t
        if f in ("BunchOfColors", "SeqOfColors", "ChainOfColors"):
            cue = [NAMES[int(i)] for i in p["oracle_info"]]
            if "touched_cubes_idx" in p:
                done = [NAMES[int(i)] for i in p["touched_cubes_idx"] if i >= 0]
            else:
                done = [NAMES[i] for i in np.flatnonzero(p["touched_cubes"] > 0)]
                if self.done:                # keep the touch order seen so far
                    old = [c for c in self.done if c in done]
                    done = old + [c for c in done if c not in old]
            pressed = int(p.get("button_press_count", p.get("button_pressed", [0]))[0])
            if t == 0:
                ev.append((f"Shown: {', '.join(cue)}.", ("shown",) + tuple(cue)))
            for c in done[len(self.done):]:
                ev.append((f"Touched: the {c} cube.", ("touch", c)))
            if pressed > self.pressed:
                ev.append(("Pressed: the button.", ("press",)))
            self.done, self.pressed = done, pressed
            if f == "BunchOfColors":
                left = [c for c in cue if c not in done]
                self.state = f"Still to touch: {', '.join(left)}." if left else "Next: press the center button."
            else:
                self.state = f"Next: touch the {cue[len(done)]} cube." if len(done) < len(cue) else "Next: press the center button."
        elif f == "ShellGameShuffleTouch":
            ns, cue, sps = int(p["num_swaps_per_env"][0]), int(p["cue_steps_per_env"][0]), int(p["steps_per_swap_per_env"][0])
            pairs = p["swap_pairs"].reshape(-1, 2).astype(int)[:ns]
            k = int(np.clip((t - cue) // max(sps, 1), 0, ns))          # swaps completed by step t
            if t == 0:
                self.k, self.slot = 0, int(p["cup_with_ball_number"][0])
                ev.append((f"Ball: under the {SLOT[self.slot]} cup.", ("ball", self.slot)))
            for a, b in pairs[self.k:k]:
                self.slot = b if self.slot == a else a if self.slot == b else self.slot
                ev.append((f"Swapped: the {SLOT[min(a, b)]} and {SLOT[max(a, b)]} cups.", ("swap", min(a, b), max(a, b))))
            self.k = k
            self.state = f"Ball: under the {SLOT[self.slot]} cup."
        elif f == "ShellGameShuffleColorLampTouch":   # colour m sits under mug m; slot_of_mug[k, m] after k swaps
            ns, cue, sps = int(p["num_swaps_per_env"][0]), int(p["cue_steps_per_env"][0]), int(p["steps_per_swap_per_env"][0])
            som = p["slot_of_mug"].reshape(-1, 3).astype(int)
            k = int(np.clip((t - cue) // max(sps, 1), 0, ns))
            if t == 0:
                self.k = 0
                ev.append(("Under the cups: " + ", ".join(f"{LAMP[m]} {SLOT[som[0, m]]}" for m in np.argsort(som[0])) + ".",
                           ("under",) + tuple(som[0])))
            for j in range(self.k, k):
                a, b = sorted(som[j][som[j] != som[j + 1]])[:2] if (som[j] != som[j + 1]).any() else (0, 0)
                ev.append((f"Swapped: the {SLOT[a]} and {SLOT[b]} cups.", ("swap", a, b)))
            self.k = k
            self.state = "Under the cups: " + ", ".join(f"{LAMP[m]} {SLOT[som[k, m]]}" for m in np.argsort(som[k])) + "."
        elif f == "BlinkCount":
            n = int(p["target_blinks"][0])
            starts = sorted(int(s) for s in p["blink_start_steps"][:n])
            seen = sum(s <= t for s in starts)
            pc = int(p["press_count"][0])
            sub = int(p.get("submit_attempted", [0])[0])
            ev += [("Blink.", ("blink",))] * (seen - self.seen)
            ev += [("Pressed: the red button.", ("press",))] * (pc - self.pc)
            if sub > self.sub:
                ev.append(("Pressed: the black button.", ("submit",)))
            self.seen, self.pc, self.sub = seen, pc, sub
            self.state = (f"Blinks: {seen}. Presses: {pc}." + (" Next: press the black button." if pc >= seen and seen == n else ""))
        elif f == "TimedTransfer":
            s = int(p["signal_step"][0])
            if t >= s and not self.green:
                self.green = True
                ev.append(("Lamp turned green.", ("green",)))
            self.state = f"Steps since green: {t - s}." if t >= s else "Lamp: white."
        self.prev = p
        return ev

    def state_note(self):
        return self.state


class RunMemory:
    """event log: an event with the same key as the previous one is counted on it, "(x3)", so runs of blinks,
    presses or identical swaps stay one note and the order of different events is kept"""

    def __init__(self):
        self.notes, self.keys, self.n = [], [], []

    def add(self, note, key):
        if self.keys and key == self.keys[-1]:
            self.n[-1] += 1
            self.notes[-1] = f"{note[:-1]} (x{self.n[-1]})."
        else:
            self.notes.append(note); self.keys.append(key); self.n.append(1)


def oracle_task(base, mem, o, v, k=16):
    """instruction + oracle notes, formatted like notes.with_notes: v = log | state | both"""
    notes = mem.notes[-k:] if v in ("log", "both") else []
    if v in ("state", "both") and o.state_note():
        notes = notes + [o.state_note()]
    return base + " Notes: " + " ".join(f"({i + 1}) {n}" for i, n in enumerate(notes)) if notes else base
