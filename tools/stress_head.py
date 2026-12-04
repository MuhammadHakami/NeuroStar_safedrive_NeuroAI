"""Robustness test of the memory head, offline: recorded drives are replayed through the head's in-car code (StartMemory.step, one
look every 0.25 s, the state carried over the drive) with the front frame corrupted, and its answers are compared with the replay
on the clean frames. Analysis only: nothing here is read at driving time, nothing is trained.

    python tools/stress_head.py <run dir> <out.json> [--max-looks 480] [route ...]
The run must hold the front frames and the drive logs (drive it with SAFEDRIVE_SAVE_RAW=1). Per corruption: how far the two answers
the start is decided on move (p[9] "a start now meets a road user within 4 s", p[2] "launch within 1 s") and how often the decision
at a stand flips at the limits the agent uses (0.3 and 0.6). The first line per drive compares the clean replay with the answers
the car logged: they have to agree, or the replay is not the car's head.
ponytail: the tele tracks are left empty (the released build does not log them, and the shipped head's answers do not move with
them: boxnorm is off), so this tests the image path of the head. Detector under corruption: add the tele frames here when the
tracks start to matter."""
import glob, json, os, re, sys
import cv2, numpy as np, torch
from PIL import Image
sys.path[:0] = ["tools", "tools/probes", "."]
import finetune_speed_dropout as F, box_tokens as BT
from safedrive_vla.models.start_memory import StartMemory
from safedrive_vla.constants import COMMAND_TO_META_COMMAND

GO_VETO, START_P = 0.3, 0.6          # the agent's limits (team_code/agent_track3.py)


def jpeg(im, q): return cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)
def patch(im):          # dirt on the lens: a grey blob over 15 % of the frame, at the same place for the whole drive
    out = im.copy(); h, w = im.shape[:2]; out[int(0.3 * h):int(0.3 * h + 0.39 * h), int(0.45 * w):int(0.45 * w + 0.39 * w)] = 110; return out

# name -> f(frame uint8 RGB, rng) ; "stale" is handled in the loop (the previous frame is shown again)
CORRUPT = {
    "clean": lambda im, rng: im,
    "dark x0.4": lambda im, rng: (im * 0.4).astype(np.uint8),
    "bright x1.6": lambda im, rng: np.clip(im * 1.6, 0, 255).astype(np.uint8),
    "contrast x0.5": lambda im, rng: np.clip(127 + (im.astype(np.float32) - 127) * 0.5, 0, 255).astype(np.uint8),
    "noise sd 15": lambda im, rng: np.clip(im + rng.normal(0, 15, im.shape), 0, 255).astype(np.uint8),
    "noise sd 40": lambda im, rng: np.clip(im + rng.normal(0, 40, im.shape), 0, 255).astype(np.uint8),
    "blur sd 2": lambda im, rng: cv2.GaussianBlur(im, (0, 0), 2.0),
    "jpeg q10": lambda im, rng: jpeg(im, 10),
    "shift 12 px": lambda im, rng: cv2.warpAffine(im, np.float32([[1, 0, 12], [0, 1, 6]]), im.shape[1::-1], borderMode=cv2.BORDER_REPLICATE),
    "lens patch 15 %": lambda im, rng: patch(im),
    "stale 30 %": lambda im, rng: im,
}


def looks_of(drive: str):
    """-> [(step, row)] of the head's looks with a saved front frame, in order."""
    by = {r["step"]: r for r in (json.loads(l) for l in open(drive + "/debug.jsonl") if l.endswith("\n"))}
    return [(s, by[s]) for s in sorted(by) if s % 5 == 0 and "p_start" in by[s] and os.path.exists(f"{drive}/raw/{s:05d}.jpg")]


def replay(sm, drive, cap):
    """-> steps [n], speeds [n], logged answers [n, 12], {corruption: answers [n, 12]} for the first `cap` looks of a drive."""
    L = looks_of(drive.rstrip("/"))[:cap]
    if len(L) < 20: return None
    box = np.zeros((len(L), BT.K, 4 * BT.HIST), np.float32); v = np.array([abs(r["v"]) for _, r in L], np.float32)
    cmd = [next(k for k, m in COMMAND_TO_META_COMMAND.items() if m == (r.get("meta") if r.get("meta") in COMMAND_TO_META_COMMAND.values() else "follow_road")) for _, r in L]
    frames = []
    for s, _ in L:
        im = cv2.cvtColor(cv2.imread(f"{drive}raw/{s:05d}.jpg", cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB); frames.append(im[: int(im.shape[0] - (im.shape[0] * 4.8) // 16)])     # as agent_safedrive.tick
    out = {}
    for name, f in CORRUPT.items():
        rng, prev, P = np.random.default_rng(0), None, []; sm.reset()
        for i, im in enumerate(frames):
            x = prev if name.startswith("stale") and prev is not None and rng.random() < 0.3 else f(im, rng); prev = x
            P.append(sm.step(Image.fromarray(np.ascontiguousarray(x)), float(v[i]), cmd[i], box[i] if sm.box else None)[0])
        out[name] = np.array(P, np.float32)
    return np.array([s for s, _ in L]), v, np.array([r["p_start"] for _, r in L], np.float32), out


def main():
    a = sys.argv[1:]; opt = {}
    if "--max-looks" in a: opt["--max-looks"] = a.pop(a.index("--max-looks") + 1); a.remove("--max-looks")
    run, out, want = a[0], a[1], set(a[2:]); cap = int(opt.get("--max-looks", 480))
    torch.cuda.set_per_process_memory_fraction(0.15); model, proc, cfg = F.load(); model.eval()
    sm = StartMemory(model, proc, os.environ.get("T3_START", "work_dirs/start_memory.pt"), int(cfg.model.world_model.rollout_steps))
    R = []       # one row per look: route, stand, logged p, per corruption p
    for drive in sorted(glob.glob(run + "/b2d_c/viz/bench2drive_*/*/")):
        route = re.search(r"bench2drive_(\d+)_", drive)[1]
        if (want and route not in want) or not os.path.isdir(drive + "raw"): continue
        got = replay(sm, drive, cap)
        if got is None: continue
        steps, v, logged, P = got
        for i, s in enumerate(steps):
            R.append(dict(route=route, stand=bool(v[i] < 0.3), logged=logged[i], **{k: P[k][i] for k in P}))
        print(route, len(steps), "looks; clean replay against the car's log, mean |p9 difference|", round(float(np.abs(P["clean"][:, 9] - logged[:, 9]).mean()), 3), flush=True)
    st = np.array([r["stand"] for r in R]); c9 = np.array([r["clean"][9] for r in R]); c2 = np.array([r["clean"][2] for r in R]); res = {}
    print(f"\n{len(R)} looks on {len({r['route'] for r in R})} drives, {int(st.sum())} at a stand")
    print("%-16s | all looks: mean |dp9| |dp2| | stand looks: 'busy' flips (p9 at %.1f), 'launch' flips (p2 at %.1f)" % ("corruption", GO_VETO, START_P))
    for name in ["logged"] + list(CORRUPT):
        p9 = np.array([r[name][9] for r in R]); p2 = np.array([r[name][2] for r in R])
        res[name] = dict(d9=float(np.abs(p9 - c9).mean()), d2=float(np.abs(p2 - c2).mean()), flip9=float(((p9 > GO_VETO) != (c9 > GO_VETO))[st].mean()), flip2=float(((p2 > START_P) != (c2 > START_P))[st].mean()))
        r = res[name]; print("%-16s | %.3f %.3f | %5.1f %% %5.1f %%" % (name, r["d9"], r["d2"], 100 * r["flip9"], 100 * r["flip2"]))
    json.dump(dict(looks=len(R), stand=int(st.sum()), drives=sorted({r["route"] for r in R}), results=res), open(out, "w"), indent=1)
    print("STRESS_DONE", out)


if __name__ == "__main__":
    if len(sys.argv) < 3:        # self-check of the pieces that need no model
        im = np.full((64, 96, 3), 120, np.uint8); rng = np.random.default_rng(0)
        assert all(f(im, rng).shape == im.shape and f(im, rng).dtype == np.uint8 for f in CORRUPT.values())
        assert CORRUPT["dark x0.4"](im, rng).mean() == 48 and (patch(im) == 110).mean() > 0.14
        print("stress_head: corruptions ok")
    else:
        main()
