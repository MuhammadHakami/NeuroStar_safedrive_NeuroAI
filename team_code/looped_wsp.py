"""Looped weight-space program (LoopedWSP) of the Track 3 decision and control core.

One transformer block (9 attention heads and one ReLU layer, no normalisation) whose
weights are all written by ``build_weights`` (nothing is trained) is applied ``PASSES``
times per simulation tick. Every pass settles one more level of the computation:

    pass 1      word tokens look at their next word ("right away", "8 m/s", "crossing pedestrian")
    pass 2      the state token pools the instruction words into intent registers
                (left / right / lane / straight / junction, requested speed)
    pass 3-4    maneuver registers (turn, lane change, go straight), "speed is forced"
    pass 4-7    speed governor: requested speed vs. the VLA's own plan (the safety veto:
                under ``cap`` the slower of the two wins), curve speed, maneuver caps, floor
    pass 8-12   feedforward + PI throttle, brake, hand-over to the baseline controller
                where the VLA's plan is kept; the steering PID and its speed-dependent
                limit (lifted towards an instructed turn) settle in passes 1-5

Tokens: the state token (speedometer, the frozen VLA's speed plan / mode / baseline
control, curve speed of the steering path, steering-error window, speed integrator) and
the words of the instruction stream (requested speed) and of the instruction being
acted on (maneuver). Perception (camera -> path, speed plan, mode) stays in the frozen
VLA and the path geometry in ``agent_track3``: this block is the decision and control
law on top of them, not a replacement for either.

    python team_code/looped_wsp.py     # self-check against the Python controller
"""

from __future__ import annotations

import math
import re

import numpy as np

PASSES = 12
MAX_TOKENS = 62                      # positions are angles of 2*pi/64
META_REGISTERS = {"m_tl": "turn_left", "m_tr": "turn_right", "m_lcl": "lane_change_left",
                  "m_lcr": "lane_change_right", "m_gs": "go_straight_intersection"}
_WORD = ("left", "right", "rexact", "lane", "straight", "sot", "junc", "cross", "cexact", "filler", "ped", "num", "val", "unit",
         "cos", "sin", "s_nf", "s_np", "s_nu", "R", "C", "stok", "sval")
_STATE_IN = ("one", "v", "vm", "vc", "fb", "thr_b", "brk_b", "I", "e0", "e1", "e2", "e3", "e4", "e5")
_POOLED = {"p_left": "left", "p_right": "R", "p_lane": "lane", "p_straight": "straight", "p_sot": "sot", "p_junc": "junc",
           "p_cross": "C", "p_stok": "stok"}
_STATE = ("p_sval", "f_left", "f_right", "f_lane", "f_straight", "f_sot", "f_junc", "f_cross", "h", "vt", "a1", "a2",
          *META_REGISTERS, "m_fr", "forced",
          "v1", "v2", "v3", "lim0", "lim", "v4", "same", "ff", "Ic", "g", "brake", "b", "In", "thr", "I_out",
          "thrf", "out_thr", "out_brk", "steer", "slim", "hi", "lo", "steer_l")
CHANNELS = _WORD + _STATE_IN + tuple(_POOLED) + _STATE
assert len(set(CHANNELS)) == len(CHANNELS), "channel names must be unique"
IDX = {c: i for i, c in enumerate(CHANNELS)}
_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?|m\s*/\s*s|[a-z]+")
_DELTA = 2.0 * math.pi / 64.0
_BIG, _GATE, _SHARP = 100.0, 1000.0, 1e6   # above any speed; above any pooled value; slope of a hard threshold


def _ex(*parts) -> dict:
    """Linear expression of channels: sum of scale * {channel: weight}."""
    out = {}
    for scale, terms in parts:
        for c, w in terms.items():
            out[c] = out.get(c, 0.0) + scale * w
    return out


class _Layer:
    """The ReLU layer under construction: hidden units and what each adds to the residual stream."""

    def __init__(self):
        self.units = []  # (input weights, bias, output weights)

    def add(self, out: str, coef: float, terms: dict, bias: float = 0.0) -> None:
        """out += coef * relu(terms + bias)"""
        self.units.append((terms, bias, {out: coef}))

    def lin(self, out: str, terms: dict) -> None:
        """out += terms"""
        self.add(out, 1.0, terms)
        self.add(out, -1.0, {c: -w for c, w in terms.items()})

    def interp(self, out: str, src: str, xs, ys) -> None:
        """out += np.interp(src, xs, ys): piecewise linear, constant beyond the ends"""
        xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
        slopes = np.concatenate([[0.0], np.diff(ys) / np.diff(xs), [0.0]])
        self.lin(out, {"one": float(ys[0])})
        for x, bend in zip(xs, np.diff(slopes)):
            self.add(out, float(bend), {src: 1.0, "one": -float(x)})

    def clip01(self, out: str, coef: float, terms: dict) -> None:
        """out += coef * clip(terms, 0, 1); constants are written as multiples of ``one``"""
        self.add(out, coef, terms)
        self.add(out, -coef, _ex((1.0, terms), (-1.0, {"one": 1.0})))


def build_weights(speed_mode: str = "force", turn_cap: float = 0.0, lc_cap: float = 0.0, straight_cap: float = 0.0,
                  min_speed: float = 0.0, kp: float = 0.5, ki: float = 0.1, kb: float = 0.5, dt: float = 0.05,
                  ff_speed=(0.0, 28.0), ff_throttle=(0.0, 0.53), lateral=(3.118357247806046, 1.3782508892109167, 0.6406067986034124),
                  steer_limit=None, cruise_cap: float = 0.0) -> dict:
    """All weights of the block, computed from the controller's constants."""
    heads = [{"qk": [("cos", "cos", math.cos(_DELTA)), ("sin", "cos", -math.sin(_DELTA)),      # the next token
                     ("sin", "sin", math.cos(_DELTA)), ("cos", "sin", math.sin(_DELTA))], "beta": 1e4,
              "ov": [("filler", "s_nf"), ("ped", "s_np"), ("unit", "s_nu")]}]
    for pooled, flag in _POOLED.items():  # the state token finds the words that carry a flag
        heads.append({"qk": [("one", flag, 1.0)], "beta": 60.0,
                      "ov": [(flag, pooled)] + ([("sval", "p_sval")] if flag == "stok" else [])})

    mlp, one = _Layer(), {"one": 1.0}
    for scratch in ("s_nf", "s_np", "s_nu", *_POOLED, "p_sval"):       # read once, then cleared
        mlp.lin(scratch, {scratch: -1.0})
    for derived in ("R", "C", "stok", "sval") + _STATE[1:]:             # recomputed in every pass
        mlp.lin(derived, {derived: -1.0})
    # --- word tokens: "right away / now / of way" is no direction, "crossing pedestrian" is no crossing,
    #     a number counts as a speed when "m/s" follows
    mlp.lin("R", {"right": 1.0}); mlp.add("R", -1.0, {"rexact": 1.0, "s_nf": 1.0}, -1.0)
    mlp.lin("C", {"cross": 1.0}); mlp.add("C", -1.0, {"cexact": 1.0, "s_np": 1.0}, -1.0)
    mlp.add("stok", 1.0, {"num": 1.0, "s_nu": 1.0}, -1.0)
    mlp.lin("sval", {"val": 1.0}); mlp.add("sval", -1.0, {"val": 1.0, "s_nu": -_BIG})
    # --- state token: intent registers (binary), requested speed
    for pooled in _POOLED:
        flag = "h" if pooled == "p_stok" else "f" + pooled[1:]
        mlp.add(flag, 1.0, {pooled: 4.0, "one": -1.5}); mlp.add(flag, -1.0, {pooled: 4.0, "one": -2.5})
    mlp.lin("vt", {"p_sval": 1.0}); mlp.add("vt", -1.0, {"p_sval": 1.0, "one": -_GATE})
    # --- maneuver registers: left wins over right, a lane word makes it a lane change
    mlp.add("m_lcl", 1.0, {"f_left": 1.0, "f_lane": 1.0}, -1.0)
    mlp.add("m_tl", 1.0, {"f_left": 1.0, "f_lane": -1.0})
    mlp.add("m_lcr", 1.0, {"f_right": 1.0, "f_left": -1.0, "f_lane": 1.0}, -1.0)
    mlp.add("m_tr", 1.0, {"f_right": 1.0, "f_left": -1.0, "f_lane": -1.0})
    # go straight: no side, and "straight / through" a junction or "straight" over a crossing
    mlp.add("a1", 1.0, {"f_sot": 1.0, "f_junc": 1.0, "f_left": -1.0, "f_right": -1.0}, -1.0)
    mlp.add("a2", 1.0, {"f_straight": 1.0, "f_cross": 1.0, "f_left": -1.0, "f_right": -1.0}, -1.0)
    mlp.add("m_gs", 1.0, {"a1": 1.0, "a2": 1.0}); mlp.add("m_gs", -1.0, {"a1": 1.0, "a2": 1.0}, -1.0)
    if cruise_cap > 0:                     # the road is just followed: no maneuver register and no requested speed
        mlp.add("m_fr", 1.0, {"h": -1.0, **{m: -1.0 for m in META_REGISTERS}}, 1.0)
    # --- speed governor
    vm, vt, vc = {"vm": 1.0}, {"vt": 1.0}, {"vc": 1.0}
    forced = {"forced": 1.0} if speed_mode in ("force", "track") else {}
    if speed_mode == "force":
        mlp.lin("forced", {"h": 1.0})
    elif speed_mode == "track":            # the requested speed, unless the VLA falls back
        mlp.add("forced", 1.0, {"h": 1.0, "fb": -1.0})
    mlp.lin("v1", vm)
    if forced:                             # v1 = requested speed if forced else the VLA's plan
        mlp.add("v1", -1.0, _ex((1.0, vm), (-1.0, vt), (_BIG, forced)), -_BIG)
        mlp.add("v1", 1.0, _ex((1.0, vt), (-1.0, vm), (_BIG, forced)), -_BIG)
    elif speed_mode == "cap":              # the safety veto: never faster than requested, slower if the VLA says so
        mlp.add("v1", -1.0, _ex((1.0, vm), (-1.0, vt), (_BIG, {"h": 1.0})), -_BIG)
    mlp.lin("v2", {"v1": 1.0})             # v2 = min(v1, curve speed) unless forced
    mlp.add("v2", -1.0, _ex((1.0, {"v1": 1.0}), (-1.0, vc), (-_BIG, forced)))
    caps = {"m_tl": turn_cap, "m_tr": turn_cap, "m_lcl": lc_cap, "m_lcr": lc_cap, "m_gs": straight_cap, "m_fr": cruise_cap}
    cap_value = {m: c for m, c in caps.items() if c > 0}
    has_cap = {m: 1.0 for m in cap_value}
    mlp.lin("v3", {"v2": 1.0})             # v3 = min(v2, cap of the maneuver)
    mlp.add("v3", -1.0, _ex((1.0, {"v2": 1.0}), (-1.0, cap_value), (_BIG, has_cap)), -_BIG)
    mlp.lin("v4", {"v3": 1.0})
    if min_speed > 0:                      # v4 = max(v3, min(floor, cap, curve speed unless forced))
        floor = {"one": min_speed}
        mlp.lin("lim0", floor); mlp.add("lim0", -1.0, _ex((1.0, floor), (-1.0, cap_value), (_BIG, has_cap)), -_BIG)
        mlp.lin("lim", {"lim0": 1.0}); mlp.add("lim", -1.0, _ex((1.0, {"lim0": 1.0}), (-1.0, vc), (-_BIG, forced)))
        mlp.add("v4", 1.0, {"lim": 1.0, "v3": -1.0})
    # --- "the governor changed nothing": the baseline controller keeps the VLA's plan
    d = _ex((_SHARP, {"v4": 1.0}), (-_SHARP, vm))
    for coef, shift in ((1.0, 2.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -2.0)):
        mlp.add("same", coef, _ex((1.0, d), (shift, one)))
    # --- feedforward (steady-state throttle at v4, piecewise linear) + PI on the speed error, brake
    err = {"v4": 1.0, "v": -1.0}
    mlp.interp("ff", "v4", ff_speed, ff_throttle)
    step = _ex((1.0, {"I": 1.0}), (dt, err))
    mlp.add("Ic", 1.0, _ex((1.0, step), (1.0, one))); mlp.add("Ic", -1.0, _ex((1.0, step), (-1.0, one))); mlp.lin("Ic", {"one": -1.0})
    mlp.clip01("g", 1.0, _ex((_SHARP, err), (0.5 * _SHARP, one)))          # g = |error| < 0.5
    mlp.clip01("g", 1.0, _ex((-_SHARP, err), (0.5 * _SHARP, one))); mlp.lin("g", {"one": -1.0})
    mlp.clip01("brake", 1.0, _ex((-kb, err), (-0.5 * kb, one)))
    mlp.clip01("b", 1.0, _ex((-_SHARP, err), (-0.5 * _SHARP, one)))        # b = braking
    mlp.add("In", 1.0, {"Ic": 1.0, "one": -1.0, "g": 2.0}); mlp.lin("In", {"g": -1.0})   # In = Ic if g else 0
    mlp.clip01("thr", 1.0, _ex((1.0, {"ff": 1.0}), (kp, err), (ki, {"In": 1.0})))
    mlp.add("I_out", 1.0, {"In": 1.0, "one": 1.0, "same": -2.0}); mlp.lin("I_out", {"one": -1.0, "same": 1.0})
    mlp.add("thrf", 1.0, {"thr": 1.0, "b": -1.0})                          # no throttle while braking
    mlp.add("out_thr", 1.0, {"thr_b": 1.0, "one": -1.0, "same": 1.0}); mlp.add("out_thr", 1.0, {"thrf": 1.0, "same": -1.0})
    mlp.add("out_brk", 1.0, {"brk_b": 1.0, "one": -1.0, "same": 1.0}); mlp.add("out_brk", 1.0, {"brake": 1.0, "same": -1.0})
    # --- steering PID on the heading-error window (newest first)
    k_p, k_d, k_i = lateral
    z = _ex((k_p + k_d, {"e0": 1.0}), (-k_d, {"e1": 1.0}), (k_i / 6.0, {f"e{k}": 1.0 for k in range(6)}))
    mlp.add("steer", 1.0, _ex((1.0, z), (1.0, one))); mlp.add("steer", -1.0, _ex((1.0, z), (-1.0, one))); mlp.lin("steer", {"one": -1.0})
    mlp.lin("steer_l", {"steer": 1.0})
    if steer_limit is not None:            # no more steering than the lateral acceleration allows at this speed
        mlp.interp("slim", "v", *steer_limit)
        for bound, turn in (("hi", "m_tr"), ("lo", "m_tl")):  # towards an instructed turn full lock stays available
            mlp.lin(bound, {"slim": 1.0}); mlp.add(bound, 1.0, {"one": 1.0 - _BIG, "slim": -1.0, turn: _BIG})
        mlp.add("steer_l", -1.0, {"steer": 1.0, "hi": -1.0}); mlp.add("steer_l", 1.0, {"steer": -1.0, "lo": -1.0})

    n, hidden = len(CHANNELS), len(mlp.units)
    qk, ov = np.zeros((len(heads), n, n)), np.zeros((len(heads), n, n))
    for k, head in enumerate(heads):
        for q, key, w in head["qk"]:
            qk[k, IDX[q], IDX[key]] = head["beta"] * w
        for src, dst in head["ov"]:
            ov[k, IDX[src], IDX[dst]] = 1.0
    w1, b1, w2 = np.zeros((hidden, n)), np.zeros(hidden), np.zeros((n, hidden))
    for k, (terms, bias, outs) in enumerate(mlp.units):
        for c, w in terms.items():
            w1[k, IDX[c]] = w
        b1[k] = bias
        for c, w in outs.items():
            w2[IDX[c], k] = w
    return {"qk": qk, "ov": ov, "w1": w1, "b1": b1, "w2": w2}


def forward(weights: dict, x: np.ndarray, passes: int = PASSES) -> np.ndarray:
    """The same block, ``passes`` times: x += attention(x); x += mlp(x)."""
    for _ in range(passes):
        attended = np.zeros_like(x)
        for qk, ov in zip(weights["qk"], weights["ov"]):
            score = x @ qk @ x.T
            p = np.exp(score - score.max(axis=1, keepdims=True))
            attended += (p / p.sum(axis=1, keepdims=True)) @ (x @ ov)
        x = x + attended
        x = x + np.maximum(x @ weights["w1"].T + weights["b1"], 0.0) @ weights["w2"].T
    return x


def _words(text: str) -> list:
    return _TOKEN_RE.findall(" ".join(text.lower().split()))


def encode(stream: str, acted: str, state: dict) -> np.ndarray:
    """Token matrix: the state token, the stream's words (speed only), the acted instruction's words (maneuver only)."""
    rows = [dict(state, one=1.0)]
    for text, is_stream in ((stream, True), (acted, False)):
        # ponytail: instructions are short; a longer one is cut (positions would wrap), raise 64 if that ever bites
        for w in _words(text)[: (MAX_TOKENS - 3) // 2]:
            if is_stream:
                number = w[0].isdigit()
                rows.append({"num": float(number), "val": float(w) if number else 0.0, "unit": float(w[0] == "m" and w[-1] == "s" and "/" in w)})
            else:
                rows.append({"left": float("left" in w), "right": float("right" in w), "rexact": float(w == "right"),
                             "lane": float("lane" in w), "straight": float("straight" in w),
                             "sot": float("straight" in w or "through" in w),
                             "junc": float("junction" in w or "intersection" in w), "cross": float("crossing" in w),
                             "cexact": float(w == "crossing"), "filler": float(w in ("away", "now", "of")),
                             "ped": float(w.startswith("pedestrian"))})
        rows.append({})  # end of segment: the last word's "next token"
    x = np.zeros((len(rows), len(CHANNELS)))
    for p, row in enumerate(rows):
        for c, value in row.items():
            x[p, IDX[c]] = value
        if p:
            x[p, IDX["cos"]], x[p, IDX["sin"]] = math.cos(p * _DELTA), math.sin(p * _DELTA)
    return x


class LoopedWSP:
    """The block with its weights, and the token interface of one tick."""

    def __init__(self, **constants):
        self.weights = build_weights(**constants)

    def step(self, stream: str, acted: str, v: float, v_model: float, v_curve: float, fallback: bool,
             base_throttle: float, base_brake: float, integral: float, window, passes: int = PASSES) -> dict:
        """``window``: heading errors of the steering path, oldest first (the lateral controller's memory)."""
        errors = list(window)[::-1][:6]
        if len(errors) == 1:
            errors.append(errors[0])                                   # no derivative on the first tick
        errors += [float(np.mean(errors))] * (6 - len(errors))        # a short window keeps its mean
        # ponytail: with one entry the padding above is exact; with 2-5 it is too (mean unchanged)
        state = {"v": v, "vm": v_model, "vc": min(v_curve, 99.0), "fb": float(fallback), "thr_b": base_throttle,
                 "brk_b": float(base_brake), "I": integral, **{f"e{k}": e for k, e in enumerate(errors)}}
        out = forward(self.weights, encode(stream, acted, state), passes)[0]
        get = lambda c: float(out[IDX[c]])  # noqa: E731
        meta = next((name for reg, name in META_REGISTERS.items() if get(reg) > 0.5), "follow_road")
        return {"steer": get("steer_l"), "throttle": get("out_thr"), "brake": get("out_brk"), "integral": get("I_out"),
                "meta": meta, "target_speed": round(get("vt"), 6) if get("h") > 0.5 else None, "v_ref": get("v4"),
                "keep_plan": get("same") > 0.5}


def demo() -> None:
    """Self-check: the looped block reproduces the Python controller of ``agent_track3`` (parser,
    governor, throttle / brake, steering PID) on the benchmark's instructions and random states,
    and twelve passes are a fixed point."""
    import json
    from pathlib import Path

    from team_code import agent_track3 as t3
    from team_code.nav_planner import LateralPIDController

    here = Path(__file__).resolve().parent
    phrases = [p for name in ("instruction_meta_commands.json", "conflict_instruction_meta_commands.json")
               for p in json.loads((here / name).read_text())]
    phrases += ["keep straight and set your speed to 6 m/s", "slide into the right lane", "follow the road",
                "drive at 8.5 m/s and make a left turn right away without stopping", "go right at the next intersection"]
    rng = np.random.default_rng(0)
    worst, cases = 0.0, 0
    for mode, caps, floor, cruise in (("force", (6.0, 7.0, 8.0), 4.0, 5.0), ("cap", (6.0, 7.0, 8.0), 0.0, 0.0), ("track", (0.0, 0.0, 0.0), 0.0, 3.5),
                                      ("off", (0.0, 7.0, 0.0), 3.0, 0.0)):
        consts = dict(speed_mode=mode, turn_cap=caps[0], lc_cap=caps[1], straight_cap=caps[2], min_speed=floor, cruise_cap=cruise)
        limit = t3.steer_limit_table(6.0) if mode in ("force", "off") else None
        wsp = LoopedWSP(ff_speed=t3.FF_SPEED, ff_throttle=t3.FF_THROTTLE, steer_limit=limit, **consts)

        class Ref(t3.Track3Mixin):  # the Python controller, fed the same inputs
            speed_mode, turn_cap, lc_cap, straight_cap, min_speed, kp, ki, kb, cruise_cap = mode, *caps, floor, 0.5, 0.1, 0.5, cruise
            config = type("C", (), {"carla_frame_rate": 0.05})
            _mode = lambda self: self.mode  # noqa: E731
        ref = Ref()
        for _ in range(1500):
            stream, acted = rng.choice(phrases), rng.choice(phrases)
            v, v_curve = float(rng.uniform(0, 20)), float(rng.choice([rng.uniform(3, 30), math.inf]))
            ref.meta, ref.target_speed = t3.parse_instruction(acted, {})[0], t3.parse_instruction(stream, {})[1]
            v_model = float(rng.choice([round(rng.uniform(0, 14), 2), ref.target_speed or 5.0, v]))
            ref.mode, ref.curve_speed, ref.speed_integral = int(rng.integers(-1, 3)), v_curve, float(rng.uniform(-1, 1))
            base = (float(rng.uniform(0, 1)), float(rng.integers(0, 2)))
            lateral = t3.LimitedLateral(limit) if limit else LateralPIDController()
            lateral._window = list(rng.uniform(-0.6, 0.6, size=int(rng.integers(0, 9))))
            lateral.free_side = t3.TURN_SIDE.get(ref.meta, 0)
            aim = rng.uniform([2.0, -3.0], [10.0, 3.0])
            integral = ref.speed_integral
            steer = lateral.step(np.linspace([0.0, 0.0], aim * 12.0, 121), v)
            throttle, brake = ref._track_speed(ref._governed_speed(v_model), v, *base)
            out = wsp.step(stream, acted, v, v_model, v_curve, ref.mode == t3.FALLBACK, *base, integral, lateral._window)
            got = (out["steer"], out["throttle"], out["brake"], out["integral"])
            worst = max(worst, max(abs(a - float(b)) for a, b in zip(got, (steer, throttle, brake, ref.speed_integral))))
            assert out["meta"] == ref.meta and out["target_speed"] == ref.target_speed, (acted, stream, out)
            cases += 1
            if cases % 500 == 0:  # twelve passes are enough: more change nothing
                again = wsp.step(stream, acted, v, v_model, v_curve, ref.mode == t3.FALLBACK, *base, integral, lateral._window, passes=PASSES + 3)
                assert all(abs(again[k] - out[k]) < 1e-9 for k in ("steer", "throttle", "brake", "integral"))
    w = wsp.weights
    print(f"{cases} cases, {len(phrases)} instructions: max |block - Python controller| = {worst:.2e}")
    print(f"block: {len(CHANNELS)} channels, {len(w['qk'])} heads, {len(w['b1'])} hidden units, "
          f"{sum(a.size for a in w.values())} weights ({sum(int(np.count_nonzero(a)) for a in w.values())} non-zero), {PASSES} passes")
    assert worst < 1e-6, worst


if __name__ == "__main__":
    demo()
