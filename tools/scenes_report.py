"""Report of the "different scenes" runs (make_scenes.py, run_scenes.sh): the same routes under each setting, beside their nominal drive.

    python scenes_report.py <work_dirs/track3 dir> <tag> <nominal run tag> [--json out.json] <setting> [<setting> ...]
Per setting: driving score of every route (. = not driven yet), mean, routes at 100, and the infractions of the routes below 100.
The nominal column is the same route file as the benchmark ships it, from the nominal run."""
import glob, json, re, sys

A = sys.argv[1:]; out = A[A.index("--json") + 1] if "--json" in A else None
A = [a for i, a in enumerate(A) if a != "--json" and (i == 0 or A[i - 1] != "--json")]
root, tag, nominal, settings = A[0], A[1], A[2], A[3:]


def drives(run):
    """route number -> (driving score, infraction kinds, scenario type)"""
    d = {}
    for p in glob.glob(f"{root}/{run}/b2d_c/res/*_res.json"):
        rec = (json.load(open(p)).get("_checkpoint", {}).get("records") or [None])[0]; m = re.search(r"bench2drive_(\d+)_safety_critical_(\w+)_res", p)
        if rec: d[m[1]] = (rec["scores"]["score_composed"], sorted(k.replace("collisions_", "c_") for k, v in rec["infractions"].items() if v and k != "min_speed_infractions"), m[2])
    return d


nom, S = drives(nominal), {s: drives(f"{tag}_{s}") for s in settings}
routes = sorted({r for d in S.values() for r in d}, key=int)
print(f"{'setting':18s} " + " ".join(f"{r:>5s}" for r in routes) + "   mean  at 100")
row = lambda name, d: print(f"{name:18s} " + " ".join(f"{d[r][0]:5.0f}" if r in d else "    ." for r in routes)
                            + (f"  {sum(d[r][0] for r in routes if r in d) / max(sum(r in d for r in routes), 1):5.1f}  {sum(d[r][0] > 99.9 for r in routes if r in d)} of {sum(r in d for r in routes)}"))
row("nominal", nom)
for s in settings: row(s, S[s])
for s in settings:
    low = [f"{r} {S[s][r][2][:24]} {S[s][r][0]:.0f} {'+'.join(S[s][r][1])}" for r in routes if r in S[s] and S[s][r][0] < 99.9]
    if low: print(f"  {s}: " + "; ".join(low))
if out:
    json.dump({"routes": [{"route": r, "type": next(d[r][2] for d in [nom, *S.values()] if r in d)} for r in routes],
               "rows": [{"setting": n, "ds": [d[r][0] if r in d else None for r in routes]} for n, d in [("nominal", nom)] + [(s, S[s]) for s in settings]]}, open(out, "w"), indent=1)
