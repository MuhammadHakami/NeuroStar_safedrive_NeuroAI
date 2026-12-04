"""Analysis only: the driving score of finished runs split by what the routes hold (results + route XML; nothing here reaches an agent).

    python ood_report.py [--json out.json] <label>=<run dir>:<routes dir> ...
A run dir is one with b2d_c/res/*_res.json; the routes dir holds the XML files the run drove. Groups: scenario family, the town
(and whether the memory head's training data holds that town), night / rain / fog of the route's weather. Small groups are printed
with their size: a mean over 3 routes is an anecdote, not a rate."""
import glob, json, os, re, sys
import xml.etree.ElementTree as ET
from collections import defaultdict

HEAD_TOWNS = {"Town01", "Town02", "Town03", "Town04", "Town05", "Town10HD", "Town12"}     # towns of the expert set the head was trained on (video_cache_stage1 / 2)
FAMILIES = (("junction turns, flows", ("junction", "enterflow", "takingpriority", "runningredlight", "blockedintersection")),
            ("obstacle passes", ("accident", "construction", "parkedobstacle", "opensdoor", "hazardatsidelane")),
            ("pedestrians, cyclists", ("pedestrian", "dynamicobject", "bicycle")),
            ("lights, signs", ("encounterredlight", "encounterstopsign")),
            ("cut-ins, braking", ("",)))          # same grouping as the release's tools/make_figures.py
family = lambda t: next(n for n, keys in FAMILIES if any(k in t for k in keys))
assert family("signalizedjunctionleftturn") == "junction turns, flows" and family("vanillanonsignalizedturnencounterstopsign") == "lights, signs" and family("hardbreakroute") == "cut-ins, braking"


def route_meta(xml):
    r = ET.parse(xml).getroot().find("route"); w = r.find("weathers"); w = dict(w[0].attrib) if w is not None and len(w) else {}
    g = lambda k, d=0.0: float(w.get(k, d)); t = re.search(r"critical_(\w+)\.xml", xml)[1]
    night, rain, fog = g("sun_altitude_angle", 90) < 0, g("precipitation") > 30, g("fog_density") > 20
    return dict(type=t, family=family(t), town=r.get("town"), seen="head saw the town" if r.get("town") in HEAD_TOWNS else "town new to the head",
                light="night" if night else "day", rain="rain" if rain else "dry", fog="fog" if fog else "no fog",
                sky="clear day" if not (night or rain or fog) else "night + rain or fog" if night and (rain or fog) else "night" if night else "day, rain or fog")


def rows(run, routes):
    out = []
    for p in sorted(glob.glob(f"{run}/b2d_c/res/*_res.json")):
        rec = json.load(open(p)).get("_checkpoint", {}).get("records") or []
        xml = f"{routes}/{os.path.basename(p)[:-9]}.xml"
        if not rec or not os.path.exists(xml): continue          # a route still driving, or one of another route set
        r = rec[0]; inf = {k: len(v) for k, v in r["infractions"].items() if v and k != "min_speed_infractions"}
        out.append(dict(route_meta(xml), route=re.search(r"bench2drive_(\d+)_", p)[1], ds=r["scores"]["score_composed"], rc=r["scores"]["score_route"], status=r["status"], inf=inf))
    return out


def table(label, R, keys=("family", "seen", "town", "sky", "light", "rain", "fog")):
    mean = lambda v: sum(v) / max(len(v), 1)
    print(f"\n== {label}: {len(R)} routes, mean driving score {mean([r['ds'] for r in R]):.2f}, at 100: {sum(r['ds'] > 99.9 for r in R)} ({100 * mean([r['ds'] > 99.9 for r in R]):.0f} %), "
          f"collision routes {sum(any(k.startswith('collisions') for k in r['inf']) for r in R)}, blocked or timed out {sum('blocked' in ' '.join(r['inf']) or 'timeout' in ' '.join(r['inf']) for r in R)}")
    out = {}
    for k in keys:
        G = defaultdict(list)
        for r in R: G[r[k]].append(r)
        print(f"  by {k}:")
        for g, v in sorted(G.items(), key=lambda x: -len(x[1])):
            out[f"{k}|{g}"] = dict(n=len(v), ds=round(mean([r["ds"] for r in v]), 2), full=sum(r["ds"] > 99.9 for r in v))
            print(f"    {g:26s} n {len(v):3d}   DS {mean([r['ds'] for r in v]):6.2f}   at 100: {sum(r['ds'] > 99.9 for r in v):3d}   route completion {mean([r['rc'] for r in v]):5.1f}")
    return out


if __name__ == "__main__":
    a = sys.argv[1:]; js = a.pop(a.index("--json") + 1) if "--json" in a else None; a = [x for x in a if x != "--json"]; J = {}
    for spec in a:
        label, rest = spec.split("=", 1); run, routes = rest.rsplit(":", 1); R = rows(run, routes); J[label] = dict(groups=table(label, R), routes=R)
        low = sorted((r for r in R if r["ds"] < 99.9), key=lambda r: r["ds"])
        print("  below 100:", ", ".join(f"{r['route']} {r['type'][:22]} {r['town']} {r['sky']} {r['ds']:.0f} {list(r['inf'])}" for r in low) or "none")
    if js: json.dump(J, open(js, "w"), indent=1)
