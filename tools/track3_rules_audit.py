"""Rule 4 check of an agent source tree, to run before a submission is packed.   python tools/track3_rules_audit.py work_dirs/devNN/src

Checks OUR files only (the organisers' own agent files keep their sensors and their instruction schedule as shipped):
  1. the only sensor type our code adds is a camera;
  2. no simulator, planner or route access (anything of carla but the VehicleControl it returns, world / actors, global plan, route planner, target points other than zeroing them);
  3. no route, town or scenario identifier in any code token (comments and docstrings may cite the routes a constant was measured on);
  4. the target points the base agent computes are zeroed before the model sees them.
Exit code 1 and the offending lines on any finding."""
import io, re, sys, tokenize
from pathlib import Path

OURS = ("agent_track3.py", "agent_track3_b2d_c.py", "agent_track3_carla_f.py", "cross_traffic.py", "tele_tracks.py", "lights.py", "stop_mark.py",
        "looped_wsp.py", "junction_wsp.py", "feasible.py", "clearance.py", "adapter.py")
ACCESS = r"carla\.(?!VehicleControl\b)|CarlaDataProvider|get_world|get_actors|_global_plan|RoutePlanner|_route_planner|far_command|next_command|opendrive|route_xml"
IDENT = r"Town\d|bench2drive|RouteScenario|route_id|route_name|scenario_name|safety_critical|language_rebuilt"


def code_tokens(path: Path):
    for t in tokenize.generate_tokens(io.StringIO(path.read_text()).readline):
        if t.type != tokenize.COMMENT and not (t.type == tokenize.STRING and t.string.lstrip("rRbBfF").startswith(('"""', "'''"))):
            yield t.start[0], t.string


def audit(src: Path) -> list:
    out = []
    for name in OURS:
        f = src / "team_code" / name
        if not f.exists(): continue
        toks = list(code_tokens(f)); text = " ".join(s for _, s in toks)
        out += [f"{name}: sensor {s}" for s in set(re.findall(r"sensor\.[a-z_.]+", text)) - {"sensor.camera.rgb"}]
        lines = {}
        for n, t in toks: lines[n] = lines.get(n, "") + t          # a line's code without its comment (carla.VehicleControl is the output type)
        out += [f"{name}:{n}: {l[:70]}" for n, l in lines.items() if re.search(ACCESS, l)]
        out += [f"{name}:{n}: {s[:70]}" for n, s in toks if re.search(IDENT, s, re.I)]
        out += [f"{name}:{n}: target points used" for n, s in toks if "target_point" in s and "zeros_like" not in " ".join(x for m, x in toks if m == n)]
    main = (src / "team_code" / "agent_track3.py").read_text()
    if 'out["target_points"] = np.zeros_like(out["target_points"])' not in main: out.append("agent_track3.py: the target points are not zeroed")
    return out


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "team_code").mkdir(); (Path(d) / "team_code" / "agent_track3.py").write_text('x = "Town12"  # fine in a comment: Town13\nimport carla\nw = carla.Client()\nc = carla.VehicleControl()\n')
        got = audit(Path(d)); assert len(got) >= 3 and any("Town12" in g for g in got) and not any("Town13" in g for g in got), got
    found = audit(Path(sys.argv[1]))
    print("\n".join(found) if found else f"rules audit of {sys.argv[1]}: no finding in {sum((Path(sys.argv[1]) / 'team_code' / n).exists() for n in OURS)} files")
    sys.exit(1 if found else 0)
