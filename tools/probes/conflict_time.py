"""Offline labels for the video cache: seconds until a moving road user reaches the ego's next 15 m of path.

    python tools/probes/conflict_time.py        # -> database/video_cache/tconf.npy  (99 = none within 6 s)
Training labels only, from the expert dataset's boxes: nothing here is read at driving time.
Same geometry as stage_labels.conflict (2.5 m of the first 15 route points, constant velocity, same-direction cars skipped),
but the first time of contact instead of a yes/no at 4 s.
"""
import gzip, json, sys
import numpy as np, torch
sys.path[:0] = ["tools"]
import video_cache as V

HORIZON, STEP, RADIUS = 6.0, 0.25, 2.5


def t_conflict(boxes, route) -> float:
    R, best = np.array(route, float)[:15], 99.0
    for b in boxes:
        s = float(b.get("speed") or 0.0)
        if b["class"] not in ("car", "walker") or s <= 1.5:
            continue
        p = np.array(b["position"][:2], float)
        if p[0] < -15 or np.hypot(*p) > 45:
            continue
        u = np.array([np.cos(b["yaw"]), np.sin(b["yaw"])])
        if abs(u[0]) > 0.94 and u[0] > 0:
            continue
        for t in np.arange(0.0, min(HORIZON, best), STEP):
            if np.hypot(*(R - (p + u * s * t)).T).min() < RADIUS:
                best = t
                break
    return best


def js(p):
    return json.load(gzip.open(p))


if __name__ == "__main__":
    # self-check: a car 20 m ahead-left crossing at 5 m/s reaches a straight path in about 2 s; a lead car going away never
    path = [[x, 0.0] for x in range(1, 16)]
    car = lambda x, y, yaw, v: dict(**{"class": "car"}, position=[x, y, 0], yaw=yaw, speed=v)
    assert abs(t_conflict([car(10, -12, np.pi / 2, 5.0)], path) - 2.0) <= 0.25
    assert t_conflict([car(10, 0, 0.0, 8.0)], path) == 99.0
    assert t_conflict([car(10, -12, np.pi / 2, 1.0)], path) == 99.0
    S, out = torch.load(f"{V.OUT}/spells.pt", weights_only=False), []
    for n, s in enumerate(S):
        d = s["path"]
        for f in s["frames"]:
            try:
                out.append(t_conflict(js(f"{d.replace('measurements', 'boxes')}/{f:04}.json.gz"), js(f"{d}/{f:04}.json.gz")["route"]))
            except OSError:
                out.append(np.nan)
        if n % 200 == 0:
            print(n, len(S), flush=True)
    out = np.array(out, np.float32)
    np.save(f"{V.OUT}/tconf.npy", out)
    print("frames", len(out), "missing", int(np.isnan(out).sum()), "within 1/2/3.5/6 s", [int((out < h).sum()) for h in (1, 2, 3.5, 6)])
