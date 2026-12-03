"""Local Track 3 Score with a per-route breakdown (mirrors the server formula).

    python tools/track3_score.py --carla-f work_dirs/x/carla_f --b2d-c work_dirs/x/b2d_c [--routes-f DIR] [--routes-c DIR]

Score = (NCR + DS) / 2 - SE. Unfinished CARLA-F routes count as all-failed,
unfinished B2D-C routes as DS 0, like on the server. Needs CARLA_ROOT (maps).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "benchmark" / "metrics"))
sys.path.insert(0, str(REPO_ROOT / "tools"))
import carla_f_metrics as cf  # noqa: E402
from run_distributed_eval import result_is_complete  # noqa: E402

EXCLUDED = {  # not scored by the server (track3 README, 2026-10-18)
    "bench2drive_193_language_rebuilt_turn_left", "bench2drive_193_language_rebuilt_turn_straight",
    "bench2drive_198_language_rebuilt_turn_right", "bench2drive_202_language_rebuilt_turn_left",
    "bench2drive_211_language_rebuilt_lane_follow",
}


def carla_f(out: Path, routes: Path, verbose: bool):
    maps = cf.CarlaMaps()
    passed, total, errors = Counter(), Counter(), []
    for xml in sorted(routes.glob("*.xml")):
        if xml.stem in EXCLUDED:
            continue
        route, gt, instructions = cf.parse_route(xml)
        viz = out / "viz" / xml.stem
        if (viz / "metric_info.json").exists():  # the layout of a packed submission.zip: no attempt folder
            info = json.loads((viz / "metric_info.json").read_text())
            traj = [tuple(float(c) for c in v["location"]) for _, v in sorted((int(k), v) for k, v in info.items())] or None
        else:
            traj = cf.load_trajectory(viz)
        done = result_is_complete(out / "res" / f"{xml.stem}_res.json") and traj is not None
        if done:
            results = cf.instruction_compliance(gt, traj, instructions, maps.get(route.attrib["town"]))
            err = cf.speed_error(route, traj)
        else:  # every instruction failed; no SE sample
            kinds = [(i["expected_behavior"].get("type", ""), i["expected_behavior"].get("direction", "")) for i in instructions]
            results = [{"category": cf.CATEGORIES.get(k, " ".join(k)), "passed": False} for k in kinds if k[0] != "target_speed"]
            err = None
        for r in results:
            total[r["category"]] += 1
            passed[r["category"]] += int(r["passed"])
        if err is not None:
            errors.append(err)
        if verbose:
            marks = " ".join(f"{r['category'].replace(' ', '')}:{'ok' if r['passed'] else 'FAIL'}" for r in results)
            print(f"  F {xml.stem[12:]:<42} {'' if done else '[MISSING] '}SE={'%.2f' % err if err is not None else 'n/a':>5} {marks}")
    ncr = 100.0 * sum(passed.values()) / max(1, sum(total.values()))
    se = sum(errors) / len(errors) if errors else float("nan")
    per_cat = {c: f"{passed[c]}/{total[c]}" for c in cf.CATEGORIES.values() if total[c]}
    return ncr, se, per_cat, len(errors)


def b2d_c(out: Path, routes: Path, verbose: bool):
    scores, infractions = [], Counter()
    for xml in sorted(routes.glob("*.xml")):
        res = out / "res" / f"{xml.stem}_res.json"
        if not result_is_complete(res):
            scores.append(0.0)
            if verbose:
                print(f"  C {xml.stem[12:]:<60} [MISSING]")
            continue
        rec = json.loads(res.read_text())["_checkpoint"]["records"][-1]
        scores.append(float(rec["scores"]["score_composed"]))
        inf = {k: len(v) for k, v in (rec.get("infractions") or {}).items() if v and k != "min_speed_infractions"}
        infractions.update(inf)
        if verbose:
            print(f"  C {xml.stem[12:]:<60} DS={scores[-1]:6.1f} RC={rec['scores']['score_route']:5.1f} {rec['status']:<10} {inf or ''}")
    return sum(scores) / max(1, len(scores)), dict(infractions)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--carla-f", type=Path)
    p.add_argument("--b2d-c", type=Path)
    track = REPO_ROOT.parent / "track3" / "routes"
    p.add_argument("--routes-f", type=Path, default=track / "carla_f")
    p.add_argument("--routes-c", type=Path, default=track / "b2d_c")
    p.add_argument("-q", "--quiet", action="store_true")
    args = p.parse_args()
    ncr = se = ds = None
    if args.carla_f:
        ncr, se, per_cat, n_se = carla_f(args.carla_f, args.routes_f, not args.quiet)
        print(f"CARLA-F  NCR={ncr:.2f}  SE={se:.2f} (n={n_se})  {per_cat}")
    if args.b2d_c:
        ds, infractions = b2d_c(args.b2d_c, args.routes_c, not args.quiet)
        print(f"B2D-C    DS={ds:.2f}  {infractions}")
    if ncr is not None and ds is not None:
        print(f"SCORE    {(ncr + ds) / 2 - se:.4f}")


if __name__ == "__main__":
    main()
