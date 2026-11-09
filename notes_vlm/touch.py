"""v9 self-progress notes: what the robot itself has touched.

The scene-event detector ignores changes made while the robot moves, so a policy that must touch several objects in
turn (or press a button several times) is never told what it has already done, and the scene after a touch often
looks the same as before it. A touch is detected from proprioception only: the end-effector descends by at least
DIP metres from the last high point, and the event is emitted (causally) once it has risen RISE metres above the
lowest point. The note describes the object at the centre of the wrist camera LEAD steps before the lowest point,
when the object is still in view. No task labels are used.
"""
import numpy as np

DIP, RISE, LEAD = 0.05, 0.02, 6
TOUCH = ("What object is in the center of the image? Answer with its color and name only, e.g. 'a red cube' "
         "or 'a black button'.")


class TouchDetector:
    def __init__(self):
        self.hi, self.lo, self.lo_t, self.t, self.down = -1e9, 1e9, -1, 0, False

    def __call__(self, z):
        """z: end-effector height. Returns the step of the touch (lowest point) when one completes, else None."""
        t, self.t, out = self.t, self.t + 1, None
        if not self.down:
            self.hi = max(self.hi, z)
            if self.hi - z >= DIP:
                self.down, self.lo, self.lo_t = True, z, t
        else:
            if z < self.lo:
                self.lo, self.lo_t = z, t
            elif z - self.lo >= RISE:
                out, self.down, self.hi = self.lo_t, False, z
        return out


def touch_events(z):
    """offline: [(emit step, touch step)] for a whole episode"""
    det, out = TouchDetector(), []
    for t, zz in enumerate(z):
        k = det(float(zz))
        if k is not None:
            out.append((t, k))
    return out


def center_crop(img, frac=0.5):
    H, W = img.shape[:2]
    h, w = int(H * frac), int(W * frac)
    return np.asarray(img)[(H - h) // 2:(H + h) // 2, (W - w) // 2:(W + w) // 2]


def touch_note(desc):
    d = desc.strip().rstrip(".")
    return None if not d or d.lower().startswith(("nothing", "none", "there is no")) else f"Touched: {d}."


def object_color(img, vocab=None):
    """Colour name of the object in a wrist crop: pixels whose chromaticity (r, g, b divided by their sum, so the
    light and dark stripes of a textured surface count as one colour) differs from the background (median of the crop
    border) by more than BG_CHROMA, or whose brightness differs by more than BG_LUM (grey and black objects), the
    largest connected group, mean of its most saturated quarter, nearest name in the v6 vocabulary (HTML16).
    None if no group of MIN_PIX pixels differs from the background."""
    from scipy import ndimage
    from notes import HTML16
    V = vocab or HTML16
    x = np.asarray(img)[..., :3].astype(np.float32)
    ch = x / (x.sum(-1, keepdims=True) + 1)
    b = np.concatenate([a.reshape(-1, a.shape[-1]) for a in (x[:2], x[-2:], x[:, :2], x[:, -2:])])
    bch = b / (b.sum(-1, keepdims=True) + 1)
    lum, blum = x.mean(-1), np.median(b.mean(-1))
    fg = (np.linalg.norm(ch - np.median(bch, 0), axis=-1) > BG_CHROMA) | (np.abs(lum - blum) > BG_LUM)
    lab, n = ndimage.label(ndimage.binary_opening(fg))
    if n == 0:
        return None
    sz = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
    if sz.max() < MIN_PIX:
        return None
    px = x[lab == int(np.argmax(sz)) + 1]
    s = px.max(1) - px.min(1)
    c = px[s >= np.quantile(s, 0.75)].mean(0)
    return min(V, key=lambda k: ((np.array([int(V[k][i:i + 2], 16) for i in (1, 3, 5)]) - c) ** 2).sum())


BG_CHROMA, BG_LUM, MIN_PIX = 0.08, 70, 20
