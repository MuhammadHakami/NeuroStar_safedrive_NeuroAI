"""Side clearance: a path that grazes a vehicle seen ahead is moved aside, also once the vehicle is out of view.

The model turns back into its lane while the rear of the obstacle it passes is still beside it (v9: 172, 169, 70), and the
front camera ranges nothing closer than 3.1 m to the bumper. Seen rear edges are therefore kept in the odometry frame.
ponytail: a vehicle is its seen edge extended LENGTH_M forward along the ego's heading; a tracked 3D box would do better.
"""
import numpy as np

HALF_M, LENGTH_M, MAX_SHIFT_M, RAMP_M = 1.25, 4.5, 0.9, 5.0   # ego half width + 0.3 m; car length; larger shifts are a blocked lane, not a graze
KEEP_S, SAME_M = 20.0, 2.0


class Clearance:
    def __init__(self):
        self.edges = []     # [x, left y, right y (odometry: point + lateral vector), time]

    def update(self, segments, xy, rot, now):
        """segments: (x, lo, hi) m in the ego frame. An edge in plain view that is not seen again is dropped."""
        fresh = [np.array([xy + rot @ np.array([x, lo]), xy + rot @ np.array([x, hi])]) for x, lo, hi in segments]
        kept = []
        for e, t in self.edges:
            mid = rot.T @ (e.mean(0) - xy)
            visible = 8.0 < mid[0] < 14.0 and abs(mid[1]) < 0.8 * mid[0]
            again = any(np.linalg.norm(f.mean(0) - e.mean(0)) < SAME_M for f in fresh)
            if not again and not visible and now - t < KEEP_S and mid[0] > -8.0:
                kept.append((e, t))
        self.edges = kept + [(f, now) for f in fresh]

    def shift(self, path, xy, rot):
        """The path, moved aside where it passes an edge by less than HALF_M and at most MAX_SHIFT_M is missing."""
        out, push = np.asarray(path, dtype=np.float64).copy(), np.zeros(len(path))
        for e, _ in self.edges:
            (xa, a), (xb, b) = (rot.T @ (p - xy) for p in e)
            x, lo, hi = (xa + xb) / 2.0, min(a, b) - HALF_M, max(a, b) + HALF_M
            beside = (out[:, 0] > x - 1.0) & (out[:, 0] < x + LENGTH_M)
            if x + LENGTH_M < 0.0 or not beside.any():
                continue
            need_left, need_right = float((out[beside, 1] - lo).max()), float((hi - out[beside, 1]).max())   # to pass on either side
            need = -need_left if need_left < need_right else need_right
            if min(need_left, need_right) <= 0.0 or abs(need) > MAX_SHIFT_M:
                continue
            gap = np.maximum(np.maximum(x - 1.0 - out[:, 0], out[:, 0] - x - LENGTH_M), 0.0)
            ramp = need * np.clip(1.0 - gap / RAMP_M, 0.0, 1.0)
            push = np.where(np.abs(ramp) > np.abs(push), ramp, push)
        out[:, 1] += push
        return out.astype(np.float32), float(push[np.argmax(np.abs(push))])


def demo():
    c, I, o = Clearance(), np.eye(2), np.zeros(2)
    path = np.stack([np.arange(1.0, 21.0), np.zeros(20)], axis=1)
    c.update([(10.0, 0.9, 2.7)], o, I, 0.0)                       # rear of a parked car 0.9 m to the right: 0.35 m too close
    moved, by = c.shift(path, o, I)
    assert abs(by + 0.35) < 1e-6 and abs(moved[10, 1] + 0.35) < 1e-6 and abs(moved[0, 1]) < 1e-6, (by, moved)
    c.update([], np.array([8.0, 0.0]), I, 1.0)                    # 2 m ahead, out of the camera's range: remembered
    assert abs(c.shift(path, np.array([8.0, 0.0]), I)[1] + 0.35) < 1e-6
    c.update([], o, I, 1.5)                                       # back in plain view and not seen: gone
    assert c.shift(path, o, I)[1] == 0.0
    c.update([(10.0, -0.9, 0.9)], o, I, 2.0)                      # the car in front of the ego: the guard's business
    assert c.shift(path, o, I)[1] == 0.0
    c.update([(10.0, 1.5, 3.3)], o, I, 3.0)                       # far enough
    assert c.shift(path, o, I)[1] == 0.0


if __name__ == "__main__":
    demo()
