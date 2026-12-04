"""Video level: when does the expert start? Memory models on the cached frame sequences (tools/video_cache.py), tested on held-out routes.

    python tools/video_train.py --model cmm|gru|none --seed 0 [--tokens read|all] [--out x.pt]
    VC_OUT=database/video_cache_lb2a python tools/video_train.py --init work_dirs/dev15/start_memory.pt --focus --target all --tokmax --tokens all+box --epochs 4 --lr 3e-4
--init: start from a trained head (its memory cell and questions kept, new questions and token kinds added); --focus: train on the spells of the
fault area only (the start at a junction manoeuvre or around an obstacle); --epochs 0: only test a head on this cache's held-out routes.
Every standing tick: launch (expert above 0.3 m/s) within 0.25 / 0.5 / 1 / 2.5 s. Compared on the same ticks with the released model's mode token.
Spells longer than the cached window are left out: their start was cut relative to the launch, a clock would read the answer.
"""
from __future__ import annotations

import argparse, functools, gzip, json, os, sys, time
import numpy as np, torch
from torch import nn
sys.path[:0] = ["tools", "."]
import finetune_speed_dropout as F, video_cache as V, box_tokens as BT
from safedrive_vla.models.start_memory import H, Net


TC = (4, 8, 14, 24)                # conflict horizons in frames of 0.25 s: 1, 2, 3.5, 6 s (tools/probes/conflict_time.py)
TG = (8, 16, 32, 48)               # a start now meets a road user within 2, 4, 8, 12 s (tools/probes/go_time.py)
VS = ((0, 0.5), (0, 3.0), (0, 6.0), (1, 0.5), (1, 3.0), (1, 6.0), (1, 9.0))     # the expert is faster than x m/s 1 s (0) / 2 s (1) ahead (tools/probes/expert_speed.py)


@functools.lru_cache(maxsize=None)
def clean(route: str) -> bool:
    """The expert drove this route without a collision or a red light (351 of the first 600 newer routes have some infraction): only those teach when to start."""
    try: inf = json.load(gzip.open(f"{route}/results.json.gz", "rt"))["infractions"]
    except OSError: return True          # no results file: nothing known against it
    return not any(inf.get(k) for k in ("collisions_vehicle", "collisions_pedestrian", "collisions_layout", "red_light"))


def load(target="launch"):
    S, lab = torch.load(f"{V.OUT}/spells.pt", weights_only=False), torch.load(f"{V.OUT}/lab.pt", weights_only=False); k = 0; out = []
    tconf = np.load(f"{V.OUT}/tconf.npy") if target != "launch" else None; tgo = np.load(f"{V.OUT}/tgo.npy") if target in ("go", "all", "drive", "light") else None; vn = np.load(f"{V.OUT}/vnext.npy") if target in ("drive", "light") else None
    for s in S:
        n = len(s["frames"]); ix = list(range(k, k + n)); k += n
        if s["last"] - s["first"] + 1 > V.CAP - 1 - V.PRE or not clean(os.path.dirname(s["path"])): continue
        f = np.array(s["frames"]); tau = s["last"] + 1 - f; y = np.array([[t <= h for h in H] for t in tau], np.float32)
        ok = (f >= s["first"]) & (f <= s["last"]); w = np.repeat(ok[:, None], len(H), 1).astype(np.float32)
        if not s["launch"]: y[:] = 0; w *= np.array([[t > h for h in H] for t in tau], np.float32)       # the recording ends: unknown near the end
        if any(i not in lab for i in ix): continue
        if tconf is not None:                 # every frame of the spell: is a road user on the next 15 m of path within h?
            yc = np.array([[tconf[i] < h * 0.25 for h in TC] for i in ix], np.float32)
            y, w = (yc, np.ones_like(yc)) if target == "conflict" else (np.concatenate([y, yc], 1), np.concatenate([w, np.ones_like(yc)], 1))     # both: one pass, a head per question
        if tgo is not None:                   # known only as far as the recording and the route go on
            yg = np.array([[tgo[i, 0] < h * 0.25 for h in TG] for i in ix], np.float32); wg = np.array([[tgo[i, 0] < h * 0.25 or tgo[i, 1] >= h * 0.25 for h in TG] for i in ix], np.float32)
            y, w = (yg, wg) if target == "go" else (np.concatenate([y, yg], 1), np.concatenate([w, wg], 1))
        if vn is not None:                    # the speed to drive next: one head for the decision and the speed it is driven at
            y = np.concatenate([y, np.array([[vn[i, k] > t for k, t in VS] for i in ix], np.float32)], 1); w = np.concatenate([w, np.array([[not np.isnan(vn[i, k]) for k, t in VS] for i in ix], np.float32)], 1)
        if target == "light":                 # the ego's light is red or yellow: asked on every frame, also the ones where fog or distance hide it
            y = np.concatenate([y, np.array([[lab[i]["light"] == "red"] for i in ix], np.float32)], 1); w = np.concatenate([w, np.ones((len(ix), 1), np.float32)], 1)
        out.append(dict(ix=ix, y=y, w=w, bypass=bool(json.load(gzip.open(f"{s['path']}/{s['first']:04}.json.gz", "rt")).get("changed_route")), route=os.path.dirname(s["path"]), test=s["test"], red=np.array([lab[i]["light"] == "red" for i in ix]), v=np.array([lab[i]["v"] for i in ix], np.float32), cmd=np.array([lab[i]["cmd"] for i in ix]) % 8, lead=np.array([lab[i]["lead"] for i in ix]), tau=tau, launch=s["launch"], kind=np.array([("red" if lab[i]["light"] == "red" else "lead" if lab[i]["lead"] < 6 else "traffic" if lab[i]["conflict"] else "walker" if lab[i]["walker"] else "free") for i in ix])))
    return out


def main():
    p = argparse.ArgumentParser(); p.add_argument("--model", default="cmm"); p.add_argument("--tokens", default="all"); p.add_argument("--seed", type=int, default=0); p.add_argument("--epochs", type=int, default=12); p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--out"); p.add_argument("--scores"); p.add_argument("--target", default="launch"); p.add_argument("--tokmax", action="store_true"); p.add_argument("--init"); p.add_argument("--focus", action="store_true"); p.add_argument("--lights", action="store_true"); p.add_argument("--boxnorm", action="store_true"); p.add_argument("--loom", action="store_true"); p.add_argument("--tele", default="tele_gt"); p.add_argument("--rank", default="wide"); p.add_argument("--smooth", action="store_true"); p.add_argument("--wsp", action="store_true"); p.add_argument("--front"); p.add_argument("--nocmd", action="store_true"); p.add_argument("--imgdrop", type=float, default=0.0); a = p.parse_args()
    ck = torch.load(a.init, map_location="cpu", weights_only=False) if a.init else None
    if ck: a.model = ck["args"]["model"]
    torch.cuda.set_per_process_memory_fraction(0.08); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); D = load(a.target)
    if os.environ.get("VC_HOLD"):          # analysis: leave one town out (its spells are the test set, nothing of it is trained on)
        for d in D: d["test"] = os.path.basename(d["route"]).startswith(os.environ["VC_HOLD"])
    tr, te = [d for d in D if not d["test"]], [d for d in D if d["test"]]
    tok, read, marg = (np.load(f"{V.OUT}/{n}.npy", mmap_mode="r") for n in ("tok", "read", "margin")); Q = {"launch": [f"{h*.25:g}s" for h in H], "conflict": [f"{h*.25:g}s" for h in TC]}; Q["both"] = [f"launch {q}" for q in Q["launch"]] + [f"conflict {q}" for q in Q["conflict"]]; Q["go"] = [f"go {h*.25:g}s" for h in TG]; Q["all"] = Q["both"] + Q["go"]; Q["drive"] = Q["all"] + [f"speed +{k + 1}s > {t:g}" for k, t in VS]; Q["light"] = Q["drive"] + ["red ahead"]
    lights = np.load(f"{V.OUT}/lights.npy", mmap_mode="r") if a.lights else None
    m = Net(a.model, tok.shape[-1], a.tokens, n_out=len(Q[a.target]), tokmax=a.tokmax, box_in=4 * BT.HIST + 2 * a.loom, box_k=BT.K * (2 if a.front else 1), light_in=lights.shape[-1] if lights is not None else 0, box_norm=a.boxnorm, wsp=a.wsp).cuda(); tele = np.load(f"{V.OUT}/{a.tele}.npy") if "box" in a.tokens else None; front = np.load(f"{V.OUT}/{a.front}.npy") if a.front else None; noise = [rng]
    def strips(d):          # the boxes of a spell as the tracker would give them: new noise every time in training, the same in the test
        one = lambda G, cam: BT.tokens(BT.noisy([[tuple(x) for x in G[i] if not np.isnan(x[0])] for i in d["ix"]], noise[0], smooth=a.smooth), rank=a.rank, cam=cam)
        return one(tele, "tele") if front is None else np.concatenate([one(tele, "tele"), one(front, "front")], 1)
    if ck:          # the trained head goes on: same cell, its questions first; what is new starts without a say (per-token scores at zero)
        sd = m.state_dict(); old = ck["sd"]; kept = [k for k in old if k in sd and sd[k].shape == old[k].shape]; sd.update({k: old[k] for k in kept})
        for k in ("head.weight", "head.bias", "tw.weight", "tw.bias"):
            if k in sd and k.startswith("tw") and k not in old: sd[k] = torch.zeros_like(sd[k])
            elif k in sd and k in old and k not in kept: sd[k][:len(old[k])] = old[k]
        m.load_state_dict(sd); print("from", a.init, "kept", len(kept), "of", len(old), "tensors; new:", sorted({k.split(".")[0] for k in sd if k not in kept}), flush=True)
    if a.wsp and not (ck and "wsp.weight" in ck["sd"]):
        m.write_wsp({j: float(q.split()[-1][:-1]) for j, q in enumerate(Q[a.target]) if q.startswith("go ")}); print("written: the track scorer of", [q for q in Q[a.target] if q.startswith("go ")], flush=True)
    if a.focus:
        n = len(tr); tr = [d for d in tr if d["bypass"] or np.isin(d["cmd"], (1, 2, 3)).any()]; print("focus: junction manoeuvres and obstacle passes,", len(tr), "of", n, "training spells", flush=True)
    opt = torch.optim.AdamW(m.parameters(), a.lr, weight_decay=0.05)
    print(vars(a), "spells train", len(tr), "test", len(te), "launches", sum(d["launch"] for d in tr), sum(d["launch"] for d in te), "weights", sum(q.numel() for q in m.parameters()) // 1000, "k", flush=True)
    def seq(B):
        T = max(len(d["ix"]) for d in B); pad = lambda x, v=0: np.concatenate([x, np.full((T - len(x),) + x.shape[1:], v, x.dtype)])
        g = lambda f: torch.from_numpy(np.stack([pad(f(d)) for d in B], 1)).cuda()
        own = 0.0 if a.tokens == "box" else 1.0          # box only: nothing of the policy goes in, not its mode token either
        return T, g(lambda d: np.asarray(tok[d["ix"][0]:d["ix"][-1] + 1], np.float32)) if "all" in a.tokens else None, g(lambda d: np.asarray(read[d["ix"][0]:d["ix"][-1] + 1], np.float32)), g(lambda d: np.stack([d["v"] / 5, own * np.clip(marg[d["ix"][0]:d["ix"][-1] + 1], -10, 10) / 5], 1).astype(np.float32)), g(lambda d: d["cmd"] * (0 if a.nocmd else 1)), g(lambda d: d["y"]), g(lambda d: d["w"]), g(strips) if tele is not None else None, g(lambda d: np.asarray(lights[d["ix"][0]:d["ix"][-1] + 1], np.float32)) if lights is not None else None
    def fwd(B):
        T, im, rd, aux, cmd, y, w, bx, lt = seq(B); st, o = m.start(len(B)), []
        if m.training and a.imgdrop and im is not None: im = im * (torch.rand(1, len(B), 1, 1, device=im.device) > a.imgdrop)      # some sequences without the image: the tracks have to answer
        for t in range(T): z, st = m(im[t] if im is not None else None, rd[t], aux[t], cmd[t], st, bx[t] if bx is not None else None, lt[t] if lt is not None else None); o.append(z)
        return torch.stack(o), y, w
    steps, total, t0 = 0, a.epochs * (len(tr) // 16 + 1), time.time()
    for ep in range(a.epochs):
        m.train(); run = []
        for k in np.array_split(rng.permutation(len(tr)), len(tr) // 16 + 1):
            steps += 1
            for g in opt.param_groups: g["lr"] = a.lr * min(1, steps / 30) * 0.5 * (1 + np.cos(np.pi * steps / total))
            o, y, w = fwd([tr[i] for i in k]); l = (nn.functional.binary_cross_entropy_with_logits(o, y, reduction="none") * w).sum() / w.sum(); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); run.append(l.item())
        if ep % 3 == 2 or ep == a.epochs - 1: print("epoch", ep, "loss", round(float(np.mean(run)), 4), f"{time.time()-t0:.0f} s", flush=True)
    m.eval(); P = []; noise[0] = np.random.default_rng(123)
    with torch.no_grad():
        for k in range(0, len(te), 16): B = te[k:k + 16]; o = fwd(B)[0].cpu().numpy(); P += [o[: len(d["ix"]), i] for i, d in enumerate(B)]
    z, y, w, rt, kd = np.concatenate(P), np.concatenate([d["y"] for d in te]), np.concatenate([d["w"] for d in te]) > 0, np.concatenate([[d["route"]] * len(d["ix"]) for d in te]), np.concatenate([d["kind"] for d in te]); mg = np.concatenate([marg[d["ix"][0]:d["ix"][-1] + 1] for d in te])
    fc = np.concatenate([np.full(len(d["ix"]), d["bypass"] or np.isin(d["cmd"], (1, 2, 3)).any()) for d in te]); res = {}
    for j, q in enumerate(Q[a.target]):
        for c in ("all", "red", "lead", "free", "traffic", "focus"):
            i = w[:, j] & ((kd == c) | (c == "all") | ((c == "focus") & fc))
            if y[i, j].sum() >= 5: res[f"{q} {c}"] = (int(y[i, j].sum()), int(i.sum()), round(F.auc(z[i, j], y[i, j]), 3), round(F.auc(mg[i], y[i, j]), 3))
    print("horizon cause: (launches, ticks, AUC model, AUC released mode token)"); [print("  ", k, v) for k, v in res.items()]
    cmd = np.concatenate([d["cmd"] for d in te]); names = Q[a.target]
    for near, far in (("3.5s", "6s"), ("go 4s", "go 8s")):     # false alarms on clear ticks (nothing within the far horizon) at the threshold that keeps 90 % of the near ones
        j, e = [k for k, q in enumerate(names) if q.endswith(near)], [k for k, q in enumerate(names) if q.endswith(far)]
        for c in (np.unique(cmd) if j else []):
            i = (cmd == c) & w[:, j[0]] & w[:, e[0]]; pos, neg = z[i, j[0]][y[i, j[0]] > 0], z[i, j[0]][y[i, e[0]] == 0]
            if len(pos) >= 20 and len(neg): print(f"   {names[j[0]]} command {c}: yes {len(pos)}  clear {len(neg)}  false alarms at 90 % recall {np.mean(neg > np.quantile(pos, 0.1)):.3f}")
    if a.scores: np.savez(a.scores, z=z, y=y, w=w, rt=rt, kd=kd, mg=mg, cmd=cmd)
    if a.out: torch.save(dict(sd=m.state_dict(), args=vars(a), d_in=tok.shape[-1]), a.out)
    print("RESULT", json.dumps({k: v[2:] for k, v in res.items()}))


if __name__ == "__main__":
    main()
