"""Tracked vehicles of the tele camera as tokens for the memory head (safedrive_vla/models/start_memory.py, tokens "box").

    python tools/box_tokens.py        # -> <VC_OUT>/tele_gt.npy [frames, KEEP, 5]: the expert set's cars projected into the tele image, with their ids
One token per track: where its box was at the last HIST head ticks (0.25 s apart): centre, width, bottom edge, seen. A car that
comes nearer is a token whose width grows and whose bottom edge sinks; the memory reads that, and each token is scored on its own
(arXiv:2611.27489 App. B: the candidates are the tracks). At driving time the tracks come from the detector on the contrast-restored
frame through BoxMOT OccluBoost (tools/probes/tele_track.py); in training from the dataset's boxes and ids, made to look like that:
on recorded runs with ground truth the tracker finds cars 25-80 px wide in 64-84 % of fog frames (198), >= 80 px in 86-88 %, and
0.4 boxes per frame match no logged car; widths 0.92 x (iqr 0.87-1.00), bottom edge -4.5 px (iqr -6.7 .. -1.1), +13 px on 216.
"""
import gzip, json, math, os, sys
import numpy as np

W, H, FOV, CAMX, CAMZ = 1024, 320, 40.0, -1.5, 2.0          # agent EXTRA_CAMERAS rgb_tele
F, CX, CY = W / (2.0 * math.tan(math.radians(FOV) / 2.0)), W / 2.0, H / 2.0
# the wide front camera sits at the same place: its tracks carry the cross traffic the tele view cannot see. Widths are put on the tele scale.
CAMS = {"tele": (W, H, F), "front": (1024, 512, 1024 / (2.0 * math.tan(math.radians(110.0) / 2.0)))}
HIST, K, KEEP = 4, 8, int(os.environ.get("BT_KEEP", 12))          # ticks per token, tokens (the widest tracks), boxes kept per frame in the cache


def project(x, y, yaw, L=2.3, Wd=1.0, Hh=0.75, cam="tele"):
    """A car on the ground in the ego frame (x ahead, y right, yaw rad; half extents) -> (u1, v1, u2, v2); None if too near or outside."""
    c, s = math.cos(yaw), math.sin(yaw); P = np.array([[x + a * L * c - b * Wd * s - CAMX, y + a * L * s + b * Wd * c, z - CAMZ] for a in (-1, 1) for b in (-1, 1) for z in (0.0, 2 * Hh)])
    if P[:, 0].min() < 2.0: return None
    w, h, f = CAMS[cam]; u, v = w / 2 + f * P[:, 1] / P[:, 0], h / 2 - f * P[:, 2] / P[:, 0]; b = (max(u.min(), 0), max(v.min(), 0), min(u.max(), w - 1), min(v.max(), h - 1))
    return b if b[2] - b[0] > 4 and b[3] - b[1] > 2 and b[0] > 2 and b[2] < w - 3 else None


def tokens(frames, rank="wide", cam="tele") -> np.ndarray:
    """frames: per head tick a list of (u1, v1, u2, v2, id) -> [T, K, 4 HIST]: the K widest tracks of each tick, newest tick first.
    rank="loom": the tracks whose box grew by more than 5 % over their last ticks come first, fastest first (a parked car beside a standing
    ego does not grow: with 25-35 tracks at an accident site the 8 widest were all parked, y3 172), then the widest."""
    out = np.zeros((len(frames), K, 4 * HIST), np.float32); cw, ch, cf = CAMS[cam]

    def grow(b, t):
        p = next((x for j in (3, 2, 1) if t - j >= 0 for x in frames[t - j] if x[4] == b[4]), None)
        g = 0.0 if p is None else (b[2] - b[0]) / max(p[2] - p[0], 1.0) - 1.0
        return g if g > 0.05 else 0.0
    for t, B in enumerate(frames):
        order = sorted(B, key=lambda b: b[0] - b[2])
        if rank == "loom": order = sorted(order, key=lambda b: -grow(b, t))        # stable: equal growth stays widest first
        for k, b in enumerate(order[:K]):
            for j in range(min(HIST, t + 1)):
                p = next((x for x in frames[t - j] if x[4] == b[4]), None)
                if p is not None: out[t, k, 4 * j:4 * j + 4] = ((p[0] + p[2]) / cw - 1.0, (p[2] - p[0]) * (F / cf) / 100.0, (2 * p[3] - ch) / ch, 1.0)
    return out


def noisy(frames, rng, weather=None, smooth=False):
    """frames: per tick a list of true (u1, v1, u2, v2, id) -> what the tracker would give in clear, night or fog (one weather per sequence).
    smooth: the width error is one factor per track with 2.5 % per frame on top, as a filtered track has it; without it 7 % per frame, which buries
    the growth of a box (8 % per 0.25 s at 3 s to contact)."""
    scale = {}
    weather = weather or rng.choice(["clear", "night", "fog"], p=[0.4, 0.3, 0.3]); small = {"clear": 1.0, "night": rng.uniform(0.85, 1.0), "fog": rng.uniform(0.3, 0.85)}[weather]
    big, shift, rename, ghost, out = (0.87 if weather == "fog" else 1.0), rng.normal(0.0, 8.0), {}, None, []
    for B in frames:
        o = []
        for u1, v1, u2, v2, i in B:
            w = u2 - u1
            if rng.random() < 0.03: rename[i] = rng.integers(10 ** 6, 10 ** 7)          # the tracker lost it and starts a new track
            if w < 15 or rng.random() > (small if w < 80 else big): continue
            if smooth: scale.setdefault(i, rng.normal(0.93, 0.07)); c, w2 = (u1 + u2) / 2 + rng.normal(0, 0.02 * w), w * scale[i] * rng.normal(1.0, 0.025)
            else: c, w2 = (u1 + u2) / 2 + rng.normal(0, 0.05 * w), w * rng.normal(0.93, 0.07)
            o.append((c - w2 / 2, v1, c + w2 / 2, v2 + rng.normal(-4.0, 5.0) + shift, rename.get(i, i)))
        if ghost is None and rng.random() < 0.08: c, w2 = rng.uniform(0, W), rng.uniform(15, 60); ghost = [c - w2 / 2, CY, c + w2 / 2, CY + rng.uniform(5, 60), rng.integers(10 ** 7, 10 ** 8)]     # a track that is no car
        if ghost is not None:
            o.append(tuple(ghost)); ghost = None if rng.random() < 0.25 else ghost
        out.append(o)
    return out


if __name__ == "__main__":
    b = project(30.0, 0.0, 0.0); assert abs((b[2] - b[0]) - 2.0 * F / (30.0 - 2.3 + 1.5)) < 2 and abs(b[3] - (CY + F * 2.0 / (30.0 - 2.3 + 1.5))) < 2, b   # the near face: 2 m wide, on the ground
    assert project(30.0, 20.0, 0.0) is None and project(1.0, 0.0, 0.0) is None
    seq = [[(500, 150, 500 + w, 200, 7)] + ([(100, 150, 400, 300, 9)] if w > 30 else []) for w in (20, 30, 40, 50, 60)]; t = tokens(seq)
    assert t.shape == (5, K, 4 * HIST) and np.allclose(t[4, 0, 1], 3.0) and np.allclose([t[4, 1, 1], t[4, 1, 5], t[4, 1, 13]], [0.6, 0.5, 0.3]) and t[2, 0, 3] == 1 and t[2, 0, 7] == 0   # widest first; a track with its own past; id 9 is new at tick 2
    rng = np.random.default_rng(0); n = [len(x) for x in noisy([[(500, 150, 540, 200, 7)]] * 400, rng, "fog")]; assert 0.25 < np.mean(np.array(n) > 0) < 0.95
    import torch
    sys.path[:0] = ["tools"]
    import video_cache as V
    S, out, CAM = torch.load(f"{V.OUT}/spells.pt", weights_only=False), [], os.environ.get("BT_CAM", "tele")
    for n, s in enumerate(S):
        for f in s["frames"]:
            B = []
            try:
                for x in json.load(gzip.open(f"{s['path'].replace('measurements', 'boxes')}/{f:04}.json.gz")):
                    if x["class"] == "car":
                        p = project(x["position"][0], x["position"][1], x["yaw"], *x["extent"], cam=CAM); B += [(*p, x["id"])] if p else []
            except OSError:
                pass
            B = sorted(B, key=lambda b: b[0] - b[2])[:KEEP]; out.append(np.array(B + [(np.nan,) * 5] * (KEEP - len(B)), np.float32))
        if n % 200 == 0: print(n, len(S), flush=True)
    out = np.array(out); np.save(f"{V.OUT}/{CAM}_gt{KEEP if KEEP != 12 else ''}.npy", out); k = (~np.isnan(out[:, :, 0])).sum(1)
    print("frames", len(out), "with a car in the tele view", int((k > 0).sum()), "boxes per frame mean", round(float(k.mean()), 2), "width px median", round(float(np.nanmedian(out[:, :, 2] - out[:, :, 0])), 1))
