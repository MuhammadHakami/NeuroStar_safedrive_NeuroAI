"""Analysis: launch timing of the memory cell on a town left out of its training (expert data only).

    for t in "" Town01 Town02 Town03 Town04 Town05 Town10; do          # stage 1 of the head's training, once per town left out
      VC_HOLD="$t" VC_OUT=database/video_cache_stage1 python tools/video_train.py --model sakana_cmm --tokens all --epochs 12 --lr 1e-3 --scores "work_dirs/loto/${t:-standard}.npz"
    done
    python tools/loto_report.py [dir of the .npz files = work_dirs/loto] [--json out.json]
Per town: AUC of "launch within 1 s" (the answer the agent starts on) and "within 2.5 s"
  seen   = standard split, the town's held-out ROUTES (the other routes of the town were trained on)
  unseen = the town left out entirely, scored on those same routes (same looks: a like-for-like pair) and on all its routes
  token  = the frozen policy's own mode token on the same looks (no memory), for scale."""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def auc(score, pos):
    s, p = np.asarray(score, float), np.asarray(pos, bool)
    if p.all() or not p.any(): return float("nan")
    r = np.argsort(np.argsort(s)) + 1.0
    return float((r[p].sum() - p.sum() * (p.sum() + 1) / 2) / (p.sum() * (~p).sum()))


if __name__ == "__main__":
    a = sys.argv[1:]; js = a.pop(a.index("--json") + 1) if "--json" in a else None; a = [x for x in a if x != "--json"]
    d = a[0] if a else f"{HERE}/../work_dirs/loto"; S = np.load(f"{d}/standard.npz", allow_pickle=True); out = {}
    town = lambda rt: np.array([os.path.basename(r).split("_")[0] for r in rt])
    print("town     routes (held-out in the standard split / all) | launch <= 1 s: seen, unseen (same routes), unseen (all routes), mode token | launch <= 2.5 s: seen, unseen (same), unseen (all)")
    for t in ("Town01", "Town02", "Town03", "Town04", "Town05", "Town10"):
        if not os.path.exists(f"{d}/{t}.npz"): continue
        U = np.load(f"{d}/{t}.npz", allow_pickle=True); ks = town(S["rt"]) == t; same = np.isin(U["rt"], np.unique(S["rt"][ks])); row = {}
        for j, name in ((2, "1s"), (3, "2.5s")):
            m = lambda Z, k: auc(Z["z"][k & Z["w"][:, j], j], Z["y"][k & Z["w"][:, j], j])
            row[name] = dict(seen=m(S, ks), unseen_same=m(U, same), unseen_all=m(U, np.ones(len(U["rt"]), bool)), token=auc(U["mg"][same & U["w"][:, j]], U["y"][same & U["w"][:, j], j]))
        row["routes"] = (int(len(np.unique(S["rt"][ks]))), int(len(np.unique(U["rt"])))); out[t] = row
        print("%-8s %3d / %3d | %.3f  %.3f  %.3f  %.3f | %.3f  %.3f  %.3f" % (t, *row["routes"], row["1s"]["seen"], row["1s"]["unseen_same"], row["1s"]["unseen_all"], row["1s"]["token"],
                                                                         row["2.5s"]["seen"], row["2.5s"]["unseen_same"], row["2.5s"]["unseen_all"]))
    g = lambda q, k: float(np.nanmean([out[t][q][k] for t in out]))
    print("mean over towns: launch <= 1 s seen %.3f, unseen (same routes) %.3f, mode token %.3f | <= 2.5 s seen %.3f, unseen %.3f" % (g("1s", "seen"), g("1s", "unseen_same"), g("1s", "token"), g("2.5s", "seen"), g("2.5s", "unseen_same")))
    if js: json.dump(out, open(js, "w"), indent=1)
