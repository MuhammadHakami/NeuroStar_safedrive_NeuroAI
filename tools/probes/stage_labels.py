"""True causes (expert logs and boxes) of every cached frame of tools/ft_fast.py -> database/ft_cache/labels.pt. Analysis only, never used by the agent.
    python tools/probes/stage_labels.py"""
import gzip, json, os, random, sys
import numpy as np, torch
sys.path[:0] = ["tools", "."]
import finetune_speed_dropout as F, ft_fast as Q

def rows_of_cache(ds, idx):
    """Same draw and shuffle as ft_fast.cache."""
    rng, rows = random.Random(0), []
    for split, sizes in Q.N.items():
        for name, n in sizes.items():
            pool = [r for r in idx if F.held_out(r[1]) == (split == "test") and Q.CLASS[name](r)]
            rows += rng.sample(pool, min(n, len(pool)))
    o = list(range(len(rows))); rng.shuffle(o); return [rows[i] for i in o]

def js(p): return json.load(gzip.open(p, "rt"))

def conflict(boxes, route, horizon=4.0):
    """(a moving car at constant velocity comes within 2.5 m of the first 15 m of the ego path within 4 s, lead gap along the path)."""
    R = np.array(route, float)[:15]; hit, lead = False, 99.0
    for b in boxes:
        if b["class"] not in ("car", "walker"): continue
        p = np.array(b["position"][:2], float); s = float(b.get("speed") or 0.0)
        if p[0] < -15 or np.hypot(*p) > 45: continue
        d = np.hypot(*(R - p).T).min()
        if b["class"] == "car" and d < 1.6 and 0 < p[0] < 16: lead = min(lead, p[0] - b["extent"][0] - 2.4)
        if s > 1.5:
            u = np.array([np.cos(b["yaw"]), np.sin(b["yaw"])])
            if abs(u[0]) > 0.94 and u[0] > 0: continue                       # same direction: lead car, not a conflict
            for t in np.arange(0, horizon, 0.25):
                if np.hypot(*(R - (p + u * s * t)).T).min() < 2.5: hit = True; break
    return hit, lead

if __name__ == "__main__":
    from omegaconf import OmegaConf
    from team_code.agent_safedrive import _repo_path
    cfg = OmegaConf.load(f"{F.ROOT}/ckpts/safedrive-vla/safedrive_vla/config.yaml")
    for k in ("encoder_ckpt", "predictor_ckpt", "action_anchor_path"): cfg.model.world_model[k] = _repo_path(cfg.model.world_model[k])
    cfg.model.action_token.codebook_path = _repo_path(cfg.model.action_token.codebook_path)
    ds, _ = F.dataset(cfg); rows = rows_of_cache(ds, F.index(ds)); out = {}
    for i, r in enumerate(rows):
        d, f = str(ds.measurements[r[0]], "utf-8"), int(ds.sample_start[r[0]])
        try: m, bx = js(f"{d}/{f:04}.json.gz"), js(f"{d.replace('measurements', 'boxes')}/{f:04}.json.gz")
        except OSError: continue
        assert abs(m["speed"] - r[2]) < 1e-3
        hit, lead = conflict(bx, m["route"])
        L = [b["state"] for b in bx if b["class"] == "traffic_light" and b["affects_ego"] and b["distance"] < 40]
        future = [js(f"{d}/{f + k:04}.json.gz")["speed"] for k in range(1, 9) if os.path.exists(f"{d}/{f + k:04}.json.gz")]
        out[i] = dict(v=r[2], v1=r[3], route=r[1], path=f"{d}/{f:04}", light=("red" if L and L[0] in ("Red", "Yellow") else "green" if L else "none"),
                      light_hazard=m["light_hazard"], vehicle=m["vehicle_hazard"], walker=m["walker_hazard"] or m["walker_close"], stop=m["stop_sign_hazard"],
                      reduced=m["speed_reduced_by_obj_type"], reduced_d=m["speed_reduced_by_obj_distance"], conflict=hit, lead=lead, junction=m["junction"], future=future)
    torch.save(out, f"{Q.OUT}/labels.pt"); meta = {r["i"]: r for r in torch.load(f"{Q.OUT}/meta.pt", weights_only=False)}
    assert all(abs(out[i]["v"] - r["v"]) < 1e-3 and out[i]["route"] == r["route"] for i, r in meta.items() if i in out)
    from collections import Counter
    for c in Q.CLASS:
        S = [out[i] for i, r in enumerate(rows) if i in out and Q.CLASS[c](r)]
        print(c, len(S), Counter(x["light"] for x in S), {k: sum(bool(x[k]) for x in S) for k in ("light_hazard", "vehicle", "walker", "stop", "conflict")}, "lead<6", sum(x["lead"] < 6 for x in S),
              "none of these", sum(not (x["light_hazard"] or x["vehicle"] or x["walker"] or x["stop"]) for x in S), Counter(str(x["reduced"]).split(".")[0] for x in S))
