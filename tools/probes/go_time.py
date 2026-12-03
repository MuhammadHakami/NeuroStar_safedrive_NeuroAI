"""Offline label: if the ego starts now and drives its way at the speed our launches have, when does it meet a moving road user?

    python tools/probes/go_time.py        # -> database/video_cache/tgo.npy  [frames, 2]: (s to the meeting, 99 = none; s of future known)
Training labels only, from the expert dataset's recorded futures (boxes carry ids and world poses): nothing here is read at driving time.
Why not tools/probes/conflict_time.py: that one looks at the next 15 m with constant velocities. On route 216 the ego waits
25 m before an oncoming flow that turns across its way: 15 m called 58 of 100 waiting ticks clear, with a car every 2.2 s.
The others take their recorded positions (flow cars do not react to the ego), so cars that turn or stop are right.
The cars of the ego's own lane now (ahead or behind, same heading: own_lane) are left out: the car behind followed the real
ego, which was faster than this one (without this, 331 of 334 held-out frames without any hazard had a "meeting").
Cars that come into the ego's way later stay in: on 216 the flow turns into the road the ego turns into, heading as the ego then.
"""
import gzip, json, os, sys
from functools import lru_cache
import numpy as np

V_GO, DELAY = 3.0, 0.3            # m/s, s: our launches at turns (v11 traces: 2.7 / 6.1 / 9.0 m after 1 / 2 / 3 s)
# a gap has to hold for a start that comes up to 1.5 s later, and for the fastest tenth of our launches (22 m after 5 s)
STARTS = ((3.0, 0.3), (3.0, 1.0), (3.0, 1.75), (4.5, 0.3))
RADIUS, FRONT = 2.5, 2.0          # m: around the ego's centre and around its front; lanes are 3.5 m apart, so a car in the next lane is no meeting
MOVING, STEP, HORIZON = 1.5, 0.25, 12.0


def own_lane(now, way) -> set:
    """now: (id, x ahead, y right, heading rad relative to the ego); way: the ego's way in its own frame.
    -> ids on the ego's way (or straight behind it) and heading along it: the lead and the follower, also in a curve."""
    W = np.r_[[[x, 0.0] for x in np.arange(-30.0, 0.0, 1.0)], [[0.0, 0.0]], np.asarray(way, float)[:, :2]]; T = np.gradient(W, axis=0); T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-6)
    out = set()
    for i, x, y, h in now:
        k = int(np.argmin(np.hypot(W[:, 0] - x, W[:, 1] - y)))
        if np.hypot(W[k, 0] - x, W[k, 1] - y) < 2.5 and np.cos(h) * T[k, 0] + np.sin(h) * T[k, 1] > 0.7: out.add(i)
    return out


def go_time(path, others, v0=0.0, skip=()):
    """The earliest meeting over STARTS (speed, delay); known as far as every one of them is."""
    if v0 >= V_GO: return 99.0, 0.0          # the question is the start of a standing or creeping ego; unknown for one that drives
    r = [go_one(path, others, v0, v, dl, skip) for v, dl in STARTS]
    return min(x[0] for x in r), min(x[1] for x in r)


def go_one(path, others, v0, v_go, delay, skip=()):
    """path: [n, 2] the ego's way from where it is. others: for t = STEP, 2 STEP, ...: [m, 4] (x, y, speed, id) of the road users then; skip: ids left out.
    -> (first t the ego is within RADIUS of a moving one, 99 if none; t up to which this is known)."""
    P = np.asarray(path, float); s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; known = 0.0
    for k, O in enumerate(others):
        t = (k + 1) * STEP; d = v_go * max(t - delay, 0.0)
        if t > HORIZON or d + FRONT > s[-1]:
            break
        O = np.asarray(O, float).reshape(-1, 4); at = lambda q: np.array([np.interp(q, s, P[:, 0]), np.interp(q, s, P[:, 1])])
        O = O[(O[:, 2] > MOVING) & ~np.isin(O[:, 3], list(skip))]
        for dd in (d, d + FRONT):
            e = at(dd)
            if len(O) and np.hypot(*(O[:, :2] - e).T).min() < RADIUS:
                return t, t
        known = t
    return 99.0, known


@lru_cache(maxsize=400)
def frame(d, f):
    p = f"{d.replace('measurements', 'boxes')}/{f:04}.json.gz"
    if not os.path.exists(p):
        return None
    B = [b for b in json.load(gzip.open(p)) if b["class"] in ("car", "walker")]
    return np.array([[b["matrix"][0][3], b["matrix"][1][3], b["speed"], b["id"]] for b in B], float).reshape(-1, 4), [(b["id"], b["position"][0], b["position"][1], b["yaw"]) for b in B]


if __name__ == "__main__":
    way = [[x, 0.0] for x in range(0, 40)]
    cross = lambda x0, y0, vy: [np.array([[x0, y0 + vy * (k + 1) * STEP, abs(vy), 7]]) for k in range(48)]
    t, known = go_one(way, cross(15.0, -30.0, 6.0), 0.0, V_GO, DELAY); assert abs(t - 4.75) <= 0.5, t        # the ego's front is at 15 m after 4.6 s, the car at y = 0 after 5 s
    assert go_one(way, cross(15.0, -42.0, 6.0), 0.0, V_GO, DELAY)[0] == 99.0 and go_time(way, cross(15.0, -42.0, 6.0))[0] < 99.0     # clear for a start now, not for one 1.75 s later
    assert go_time(way, cross(15.0, -30.0, 30.0))[0] == 99.0                              # gone before the ego is there
    assert go_time(way, [np.array([[x, -3.5, 8.0, 7]]) for x in np.arange(60, 0, -2.0)])[0] == 99.0   # oncoming in the next lane
    behind = [np.array([[x, 0.0, 8.0, 7]]) for x in np.arange(-20, 60, 2.0)]
    assert go_time(way, behind)[0] < 99.0 and go_time(way, behind, skip=own_lane([(7, -22.0, 0.0, 0.0)], way))[0] == 99.0      # the car behind followed a faster ego
    assert own_lane([(1, 30.0, -3.5, np.pi), (2, 20.0, -20.0, 0.1), (3, 12.0, 0.5, 0.05)], way) == {3}      # not the oncoming car, not one of another road
    bend = [[10 * np.sin(a), 10 * (1 - np.cos(a))] for a in np.linspace(0, np.pi / 2, 16)]      # a right bend: the lead is 10 m to the side, heading 90 deg off
    assert own_lane([(4, 10.0, 9.5, np.pi / 2), (5, 10.0, 9.5, -np.pi / 2)], bend) == {4} and go_time(way, behind, 5.0) == (99.0, 0.0)
    assert go_time(way, cross(15.0, 0.0, 0.0))[0] == 99.0                                 # a standing car is not this label's business
    assert go_time(way, cross(15.0, -60.0, 6.0)[:8]) == (99.0, 2.0)                       # the recording ends: known for 2 s only
    import torch
    sys.path[:0] = ["tools"]
    import video_cache as V
    S, out = torch.load(f"{V.OUT}/spells.pt", weights_only=False), []
    for n, s in enumerate(S):
        d = s["path"]
        for f in s["frames"]:
            try:
                m = json.load(gzip.open(f"{d}/{f:04}.json.gz")); M = np.array(m["ego_matrix"])
                way = np.r_[[M[:2, 3]], (M @ np.c_[np.array(m["route"])[:, :2], np.zeros(len(m["route"])), np.ones(len(m["route"]))].T).T[:, :2]]
                others = []
                for k in range(1, int(HORIZON / STEP) + 1):
                    o = frame(d, f + k)
                    if o is None: break
                    others.append(o[0])
                out.append(go_time(way, others, float(m["speed"]), own_lane(frame(d, f)[1], m["route"])))
            except OSError:
                out.append((np.nan, 0.0))
        if n % 200 == 0: print(n, len(S), flush=True)
    out = np.array(out, np.float32); np.save(f"{V.OUT}/tgo.npy", out); old = np.load(f"{V.OUT}/tconf.npy")
    print("frames", len(out), "missing", int(np.isnan(out[:, 0]).sum()), "meeting within 2/4/8/12 s", [int((out[:, 0] < h).sum()) for h in (2, 4, 8, 12)], "known >= 4/8/12 s", [int((out[:, 1] >= h).sum()) for h in (4, 8, 12)])
    print("15 m label clear (> 6 s) but a meeting within 8 s:", int(((old > 6) & (out[:, 0] < 8)).sum()), " 15 m label < 3.5 s but no meeting:", int(((old < 3.5) & (out[:, 0] > 12) & (out[:, 1] >= 8)).sum()))
