"""Route sets for the generalization runs (scripts/robustness.sh): the B2D-C routes the track does not use, and "different scenes"
of some of them with the simulator as the world model.

    python tools/make_scenes.py <the track's b2d_c routes dir> [out dir = work_dirs/robustness/routes]
      -> <out>/nontrack/         the routes of benchmark/data/b2d_c that are not track routes (links)
         <out>/<weather>/        8 of them under each of six weather / light settings
         <out>/<flow>/           6 junction routes under each of four traffic-flow settings
Routes of the scenes: the lowest-numbered non-track route of each scenario type, fixed before any of them was driven. Weather: six
settings built from the parameters the benchmark's own files use; only the <weather> entries change. Traffic: only the speed of the
oncoming / crossing flow of the junction scenario and the distance between its cars change (the benchmark's files use 8-14 m/s and
gaps from 5-24 m up to 25-38 m: two settings at the edges of that range, two outside it). Route files are simulator inputs: no
agent reads them."""
import glob, os, re, sys
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TYPES = ("signalizedjunctionleftturn", "nonsignalizedjunctionleftturn", "nonsignalizedjunctionrightturn", "oppositevehiclerunningredlight",
         "constructionobstacletwoways", "parkedobstacle", "pedestriancrossing", "vanillasignalizedturnencounterredlight")
KEYS = ("sun_altitude_angle", "cloudiness", "precipitation", "precipitation_deposits", "wetness", "fog_density", "wind_intensity")
WEATHER = {"clear_noon": (90, 5, 0, 0, 0, 2, 10), "low_sun": (15, 5, 0, 0, 0, 2, 10), "hard_rain": (45, 100, 100, 90, 0, 7, 100),
           "dense_fog": (45, 5, 0, 0, 0, 50, 10), "night_clear": (-90, 40, 0, 50, 0, 2, 10), "night_storm_fog": (-90, 100, 100, 90, 100, 100, 100)}
FLOW_TYPES = ("signalizedjunctionleftturn", "nonsignalizedjunctionleftturn", "nonsignalizedjunctionrightturn", "signalizedjunctionrightturn",
              "signalizedjunctionleftturnenterflow", "nonsignalizedjunctionleftturnenterflow")
FLOWS = {"flow_slow_dense": (6, 8, 14), "flow_fast_dense": (14, 12, 20), "flow_fast_sparse": (17, 35, 50), "flow_slow_sparse": (8, 30, 45)}      # m/s, gap from-to m
number = lambda p: int(re.search(r"bench2drive_(\d+)_", p)[1])

if __name__ == "__main__":
    track, out = os.path.realpath(sys.argv[1]), os.path.abspath(sys.argv[2] if len(sys.argv) > 2 else f"{ROOT}/work_dirs/robustness/routes")
    used = {os.path.basename(p) for p in glob.glob(f"{track}/*.xml")}; assert used, f"no route files in {track}"
    nontrack = sorted(p for p in glob.glob(f"{ROOT}/benchmark/data/b2d_c/*.xml") if os.path.basename(p) not in used)
    os.makedirs(f"{out}/nontrack", exist_ok=True)
    for p in nontrack:
        link = f"{out}/nontrack/{os.path.basename(p)}"
        if not os.path.lexists(link): os.symlink(p, link)
    first = lambda t: min((p for p in nontrack if p.endswith(f"_safety_critical_{t}.xml")), key=number)
    picked, flows = [first(t) for t in TYPES], [first(t) for t in FLOW_TYPES]
    for name, values in WEATHER.items():
        os.makedirs(f"{out}/{name}", exist_ok=True)
        for p in picked:
            tree = ET.parse(p)
            for w in tree.getroot().find("route").find("weathers"):
                for k, v in zip(KEYS, values): w.set(k, f"{float(v):.1f}")
            tree.write(f"{out}/{name}/{os.path.basename(p)}", encoding="UTF-8", xml_declaration=True)
    for name, (speed, lo, hi) in FLOWS.items():
        os.makedirs(f"{out}/{name}", exist_ok=True)
        for p in flows:
            tree = ET.parse(p); sc = [s for s in tree.getroot().iter("scenario") if s.find("flow_speed") is not None]; assert sc, p
            for s in sc: s.find("flow_speed").set("value", str(speed)); s.find("source_dist_interval").set("from", str(lo)); s.find("source_dist_interval").set("to", str(hi))
            tree.write(f"{out}/{name}/{os.path.basename(p)}", encoding="UTF-8", xml_declaration=True)
    check = ET.parse(f"{out}/night_clear/{os.path.basename(picked[0])}").getroot().find("route")
    assert all(w.get("sun_altitude_angle") == "-90.0" for w in check.find("weathers")) and len(check.find("waypoints")) > 5
    assert next(ET.parse(f"{out}/flow_fast_dense/{os.path.basename(flows[0])}").getroot().iter("flow_speed")).get("value") == "14"
    print(f"{len(nontrack)} non-track routes; weather scenes: {len(WEATHER)} settings x routes {' '.join(str(number(p)) for p in picked)}; "
          f"traffic scenes: {len(FLOWS)} settings x routes {' '.join(str(number(p)) for p in flows)} -> {out}")
