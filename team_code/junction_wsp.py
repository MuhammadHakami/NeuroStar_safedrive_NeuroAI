"""The start / hold / drive-through decision at junction maneuvers and passes, as a weight-space program.

``reference(s)`` is the decision rule of ``agent_track3._start_from_video`` (head-deciding agent) as a pure function of scalars;
``JunctionWSP.step(s)`` computes the same with one ReLU layer whose weights are all written by ``build`` (the technique of
``looped_wsp``: nothing is trained yet, the layer is applied PASSES times, every pass settles one more level). The rule's inputs are
the memory head's answers, the tracker's arrival time, the path's bend offset, speeds and the wait counters; its outputs one of four
actions and the updated counters and latches. Written this way the constants are weights of the decision block, open to training later.

    python -m team_code.junction_wsp      # self-check: block == reference on random states
"""
from __future__ import annotations

import numpy as np

from team_code.looped_wsp import _BIG, _SHARP, _Layer, _ex

PLAN, ZERO, COMMIT, LAUNCH = 0, 1, 2, 3
CONST = dict(START_BELOW=1.5, ROLL_YIELD_BELOW=4.0, COMMIT_SPEED=6.0, START_SPEED=3.0, BRAKE_SPEED=0.4, BEND_M=2.5, GAP_S=3.5, GO_VETO=0.3,
             START_P=0.6, STAY_P=0.1, START_WAIT_TICKS=3600, HEAD_WAIT_TICKS=800, START_STOOD=15, BEND_TICKS=5, COMMIT_TICKS=60, START_PUSH=40, WAIT_BUDGET_TICKS=2400)
REALS = ("v", "own", "b", "a", "pm", "p", "margin", "vh")                       # ego speed, planned speed, bend offset to the left, soonest
#                                                                               arrival (99: none), P(meet), P(start), nav margin, head speed
FLAGS = ("H", "T", "G", "L", "P", "O", "PG", "R", "F", "S")                     # latch, approaching, latch go, left turn, passing, pulled out,
#                                                                               pass go, red read, start history full, held short
COUNTS = ("push", "commit", "bend", "ht", "hp", "sw", "stood")                  # ticks; ht / hp: held at a turn / a pass, sw: start wait
OUT_STATE = ("push", "commit", "bend", "ht", "hp", "sw", "G", "PG", "S", "crossing")
OUT_FLAGS = ("act_zero", "act_commit", "act_launch", "gap_hold", "head_yield", "cross_go")
PASSES = 18
LIMIT = 99.0          # reals are clipped to +-LIMIT at the block's input (speeds, seconds, metres and probabilities are far below)


def reference(s: dict, K: dict = CONST) -> dict:
    """The rule, statement for statement as in agent_track3 (dev28). -> action, speed of a profile, new state, debug flags."""
    o = {k: s[k] for k in ("push", "commit", "bend", "ht", "hp", "sw", "G", "PG", "S")}; o.update(crossing=0, gap_hold=0, head_yield=0, cross_go=0, speed=0.0)
    def done(act): o["act"] = act; return o
    o["push"] = s["push"] - 1 if s["push"] > 0 and s["v"] < K["START_BELOW"] else 0
    o["commit"] = s["commit"] - (s["commit"] > 0)
    if o["commit"] > 0 and o["push"] == 0 and s["own"] < K["COMMIT_SPEED"]:
        o["speed"] = max(K["COMMIT_SPEED"], s["vh"]); return done(COMMIT)
    turn = bool(s["T"] and not s["G"])
    around = bool(not s["H"] and s["P"] and (not s["O"] or s["v"] < 0.5) and not s["PG"])
    if turn and s["L"] and s["b"] >= K["BEND_M"] and s["a"] < K["GAP_S"] and s["sw"] + s["ht"] < K["WAIT_BUDGET_TICKS"]:
        o["sw"], o["bend"], o["gap_hold"] = s["sw"] + 1, 0, 1; return done(ZERO)
    in_bend = bool(turn and s["L"] and s["b"] >= K["BEND_M"] and s["v"] > K["START_BELOW"] and not s["R"])
    o["bend"] = s["bend"] + 1 if in_bend else 0
    if (turn or around) and s["pm"] > K["GO_VETO"] and not in_bend and s["v"] < K["ROLL_YIELD_BELOW"] and s["own"] > 0.5:
        key = "ht" if turn else "hp"; o[key] = s[key] + 1
        if o[key] < (K["HEAD_WAIT_TICKS"] if turn else K["START_WAIT_TICKS"]):
            o["head_yield"] = 1
            if turn: o["S"] = 1
            return done(ZERO)
    if o["bend"] >= K["BEND_TICKS"] and s["own"] > 0.5:
        o["G"], o["crossing"], o["commit"], o["cross_go"] = 1, 1, K["COMMIT_TICKS"], 1
    if s["v"] > K["START_BELOW"] or not s["F"]:
        return done(PLAN)
    go = s["margin"] > 0.0 and s["p"] > K["START_P"]
    waited = bool(s["H"]) and o["ht"] >= K["HEAD_WAIT_TICKS"]
    go = go and not (s["pm"] > K["GO_VETO"] and not waited)
    if s["H"] and s["a"] < K["GAP_S"] and s["v"] < 0.5:
        o["sw"] = o["sw"] + 1; go = go and o["sw"] + o["ht"] >= K["WAIT_BUDGET_TICKS"]
    if go and s["stood"] >= K["START_STOOD"]:
        short = bool(s["H"]) and bool(o["S"])
        if s["H"]: o["S"] = 0
        if short and s["own"] > 0.5:
            return done(PLAN)
        o["push"] = K["START_PUSH"]
        if s["H"] or s["P"]:
            o["commit"] = K["COMMIT_TICKS"]
            if s["H"]: o["G"] = 1
            else: o["PG"] = 1
    if o["push"] > 0 and s["margin"] > 0.0 and s["own"] < K["START_SPEED"]:
        o["speed"] = max(K["START_SPEED"], s["vh"]); return done(LAUNCH)
    if s["p"] < K["STAY_P"] and s["own"] > K["BRAKE_SPEED"] and s["v"] < 0.3:
        return done(ZERO)
    return done(PLAN)


_DERIVED = ("c_v15", "c_v15lt", "c_v05", "c_v03", "c_v4", "c_own05", "c_ownC", "c_ownS", "c_ownB", "c_b", "c_a", "c_pm", "c_p", "c_ps", "c_m", "c_sw", "c_stood",
            "push1", "commit1", "c_c1", "c_p1", "turn", "X", "around", "TA", "r2", "gap0", "inb", "r5", "alive5", "bend1", "sw1", "hc", "hct", "hcp",
            "ht1", "hp1", "c_ht", "c_hp", "r7t", "r7p", "alive7", "short1", "c_bt", "cg", "G1", "commit2", "Y", "r9", "alive9", "waited", "veto",
            "go0", "gate", "sw2", "c_sw2", "Z", "go", "gs", "pop", "ps", "r12", "st", "push2", "sth", "commit3", "HP", "stH", "G2", "stp", "PG1", "short2",
            "alive12", "c_push2", "r13", "r14", "o_zero", "o_speedc", "o_speedl")
CHANNELS = ("one",) + REALS + FLAGS + COUNTS + _DERIVED
IDX = {c: i for i, c in enumerate(CHANNELS)}
assert len(IDX) == len(CHANNELS)


def build(K: dict = CONST) -> dict:
    m, one = _Layer(), {"one": 1.0}
    for d in _DERIVED:                                  # recomputed in every pass
        m.lin(d, {d: -1.0})
    def gt(out, terms, c):                              # out = terms > c
        m.clip01(out, 1.0, _ex((_SHARP, terms), (-_SHARP * c, one)))
    def lt(out, terms, c):
        m.clip01(out, 1.0, _ex((-_SHARP, terms), (_SHARP * c, one)))
    def AND(out, pos, neg=()):                          # 0/1 registers
        m.add(out, 1.0, _ex((1.0, {c: 1.0 for c in pos}), (-1.0, {c: 1.0 for c in neg})), -(len(pos) - 1.0))
    def OR(out, terms):                                 # clip of a sum of 0/1 terms (a term may be 1 - x)
        m.clip01(out, 1.0, terms)
    def gated(out, terms, on, n_on):                    # out += terms (>= 0) if all the `on` registers are 1
        m.add(out, 1.0, _ex((1.0, terms), (_BIG * 100, {c: 1.0 for c in on})), -_BIG * 100 * n_on)
    gt("c_v15", {"v": 1.0}, K["START_BELOW"]); lt("c_v05", {"v": 1.0}, 0.5); lt("c_v03", {"v": 1.0}, 0.3); lt("c_v4", {"v": 1.0}, K["ROLL_YIELD_BELOW"])
    gt("c_own05", {"own": 1.0}, 0.5); lt("c_ownC", {"own": 1.0}, K["COMMIT_SPEED"]); lt("c_ownS", {"own": 1.0}, K["START_SPEED"]); gt("c_ownB", {"own": 1.0}, K["BRAKE_SPEED"])
    gt("c_b", {"b": 1.0}, K["BEND_M"] - 1e-5);        # the rule says >=: the path is quantised and b == BEND_M occurs (v19: 27 ticks)
    lt("c_a", {"a": 1.0}, K["GAP_S"]); gt("c_pm", {"pm": 1.0}, K["GO_VETO"]); gt("c_p", {"p": 1.0}, K["START_P"])
    lt("c_ps", {"p": 1.0}, K["STAY_P"]); gt("c_m", {"margin": 1.0}, 0.0); lt("c_sw", {"sw": 1.0, "ht": 1.0}, K["WAIT_BUDGET_TICKS"] - 0.5); gt("c_stood", {"stood": 1.0}, K["START_STOOD"] - 0.5)
    lt("c_v15lt", {"v": 1.0}, K["START_BELOW"])                                        # strictly below: at v == START_BELOW the push ends
    m.add("push1", 1.0, {"push": 1.0, "one": -1.0, "c_v15lt": _BIG * 100}, -_BIG * 100)  # push - 1 while it runs and the ego is slow, else 0
    m.add("commit1", 1.0, {"commit": 1.0, "one": -1.0})
    gt("c_c1", {"commit1": 1.0}, 0.5); lt("c_p1", {"push1": 1.0}, 0.5)
    AND("turn", ("T",), ("G",))
    OR("X", {"one": 1.0, "O": -1.0, "c_v05": 1.0})                                     # not pulled out, or standing
    AND("around", ("P", "X"), ("H", "PG"))
    OR("TA", {"turn": 1.0, "around": 1.0})
    AND("r2", ("c_c1", "c_p1", "c_ownC"))                                              # a start that is being driven through
    AND("gap0", ("turn", "L", "c_b", "c_a", "c_sw"))
    AND("inb", ("turn", "L", "c_b", "c_v15"), ("R",))
    AND("r5", ("gap0",), ("r2",))                                                      # held at the bend: an arrival is read
    m.add("alive5", 1.0, {"one": 1.0, "r2": -1.0, "r5": -1.0})
    gated("bend1", {"bend": 1.0}, ("r2",), 1); gated("bend1", {"bend": 1.0, "one": 1.0}, ("alive5", "inb"), 2)
    m.lin("sw1", {"sw": 1.0, "r5": 1.0})
    AND("hc", ("TA", "c_pm", "c_v4", "c_own05", "alive5"), ("inb",))
    AND("hct", ("hc", "turn")); AND("hcp", ("hc", "around"))
    m.lin("ht1", {"ht": 1.0, "hct": 1.0}); m.lin("hp1", {"hp": 1.0, "hcp": 1.0})
    lt("c_ht", {"ht1": 1.0}, K["HEAD_WAIT_TICKS"] - 0.5); lt("c_hp", {"hp1": 1.0}, K["START_WAIT_TICKS"] - 0.5)
    AND("r7t", ("hct", "c_ht")); AND("r7p", ("hcp", "c_hp"))                           # held by the head's answer
    m.add("alive7", 1.0, {"alive5": 1.0, "r7t": -1.0, "r7p": -1.0})
    OR("short1", {"S": 1.0, "r7t": 1.0})
    gt("c_bt", {"bend1": 1.0}, K["BEND_TICKS"] - 0.5)
    AND("cg", ("alive7", "c_bt", "c_own05"))                                           # rolled into the bend: driven through
    OR("G1", {"G": 1.0, "cg": 1.0})
    m.lin("commit2", {"commit1": 1.0}); m.add("commit2", 1.0, {"one": K["COMMIT_TICKS"], "commit1": -1.0, "cg": _BIG * 100}, -_BIG * 100)
    OR("Y", {"c_v15": 1.0, "one": 1.0, "F": -1.0})
    AND("r9", ("alive7", "Y"))
    m.add("alive9", 1.0, {"alive7": 1.0, "r9": -1.0})
    AND("waited", ("H",), ("c_ht",))
    AND("veto", ("c_pm",), ("waited",))
    AND("go0", ("c_m", "c_p"), ("veto",))
    AND("gate", ("alive9", "H", "c_a", "c_v05"))
    m.lin("sw2", {"sw1": 1.0, "gate": 1.0})
    gt("c_sw2", {"sw2": 1.0, "ht1": 1.0}, K["WAIT_BUDGET_TICKS"] - 0.5)
    OR("Z", {"one": 1.0, "gate": -1.0, "c_sw2": 1.0})
    AND("go", ("go0", "Z"))
    AND("gs", ("alive9", "go", "c_stood"))
    AND("pop", ("gs", "H"))
    AND("ps", ("pop", "short1"))
    AND("r12", ("ps", "c_own05"))                                                      # held short before: the plan rolls on to its line
    AND("st", ("gs",), ("r12",))
    m.lin("push2", {"push1": 1.0}); m.add("push2", 1.0, {"one": K["START_PUSH"], "push1": -1.0, "st": _BIG * 100}, -_BIG * 100)
    OR("HP", {"H": 1.0, "P": 1.0})
    AND("sth", ("st", "HP"))
    m.lin("commit3", {"commit2": 1.0}); m.add("commit3", 1.0, {"one": K["COMMIT_TICKS"], "commit2": -1.0, "sth": _BIG * 100}, -_BIG * 100)
    AND("stp", ("st", "P"), ("H",))
    AND("stH", ("st", "H")); OR("G2", {"G1": 1.0, "stH": 1.0}); OR("PG1", {"PG": 1.0, "stp": 1.0})
    m.lin("short2", {"short1": 1.0, "ps": -1.0})
    m.add("alive12", 1.0, {"alive9": 1.0, "r12": -1.0})
    gt("c_push2", {"push2": 1.0}, 0.5)
    AND("r13", ("alive12", "c_push2", "c_m", "c_ownS"))                                # a launch
    AND("r14", ("alive12", "c_ps", "c_ownB", "c_v03"), ("r13",))                       # a launch nothing in the video supports
    m.lin("o_zero", {"r5": 1.0, "r7t": 1.0, "r7p": 1.0, "r14": 1.0})
    m.lin("o_speedc", {"one": K["COMMIT_SPEED"]}); m.add("o_speedc", 1.0, {"vh": 1.0, "one": -K["COMMIT_SPEED"]})
    m.lin("o_speedl", {"one": K["START_SPEED"]}); m.add("o_speedl", 1.0, {"vh": 1.0, "one": -K["START_SPEED"]})
    n, hidden = len(CHANNELS), len(m.units)
    w1, b1, w2 = np.zeros((hidden, n)), np.zeros(hidden), np.zeros((n, hidden))
    for k, (terms, bias, outs) in enumerate(m.units):
        for c, w in terms.items(): w1[k, IDX[c]] = w
        b1[k] = bias
        for c, w in outs.items(): w2[IDX[c], k] = w
    return {"w1": w1, "b1": b1, "w2": w2}


class JunctionWSP:
    def __init__(self, K: dict = CONST):
        self.K, self.w = dict(K), build(K)

    def step(self, s: dict) -> dict:
        x = np.zeros(len(CHANNELS)); x[IDX["one"]] = 1.0
        # an infinite input (no arrival read, a margin without a rival) times a zero weight is NaN in the product (v18: every route
        # crashed on it): reals enter clipped to +-LIMIT, far beyond every threshold, so the decision is the rule's
        for k in REALS: x[IDX[k]] = float(np.clip(np.nan_to_num(float(s[k]), nan=0.0, posinf=LIMIT, neginf=-LIMIT), -LIMIT, LIMIT))
        for k in FLAGS + COUNTS: x[IDX[k]] = float(s[k])
        for _ in range(PASSES):
            x = x + self.w["w2"] @ np.maximum(self.w["w1"] @ x + self.w["b1"], 0.0)
        g = lambda c: float(x[IDX[c]]); r = lambda c: int(round(g(c)))
        act = COMMIT if r("r2") else ZERO if r("o_zero") else LAUNCH if r("r13") else PLAN
        return dict(act=act, speed=g("o_speedc") if act == COMMIT else g("o_speedl") if act == LAUNCH else 0.0, push=r("push2"), commit=r("commit3"),
                    bend=r("bend1"), ht=r("ht1"), hp=r("hp1"), sw=r("sw2"), G=r("G2"), PG=r("PG1"), S=r("short2"), crossing=r("cg"),
                    gap_hold=r("r5"), head_yield=r("r7t") + r("r7p"), cross_go=r("cg"))


def random_state(rng) -> dict:
    s = {"v": float(rng.choice([0.0, rng.uniform(0, 0.6), rng.uniform(0, 9)])), "own": float(rng.choice([0.0, rng.uniform(0, 12)])),
         "b": float(rng.uniform(-1, 6)), "a": float(rng.choice([99.0, np.inf, rng.uniform(0, 9)])), "pm": float(rng.uniform(0, 1)), "p": float(rng.uniform(0, 1)),
         "margin": float(rng.choice([rng.uniform(-2, 8), np.inf, -np.inf, 250.0])), "vh": float(rng.choice([0.0, 2.0, 4.5, 8.0]))}
    s.update({f: int(rng.random() < 0.5) for f in FLAGS})
    if not s["H"]: s["T"] = s["G"] = s["S"] = 0                      # no latch: nothing is approached, started or held short
    K = CONST
    s.update(push=int(rng.choice([0, 0, rng.integers(0, 41)])), commit=int(rng.choice([0, 0, rng.integers(0, 61)])), bend=int(rng.integers(0, 9)),
             ht=int(rng.choice([0, rng.integers(0, 900), K["HEAD_WAIT_TICKS"] - 2, K["HEAD_WAIT_TICKS"] - 1, K["HEAD_WAIT_TICKS"]])),
             hp=int(rng.choice([0, rng.integers(0, 3700), K["START_WAIT_TICKS"] - 2, K["START_WAIT_TICKS"] - 1])),
             sw=int(rng.choice([0, rng.integers(0, 2600), K["WAIT_BUDGET_TICKS"] - 2, K["WAIT_BUDGET_TICKS"] - 1, K["WAIT_BUDGET_TICKS"], K["WAIT_BUDGET_TICKS"] - 801])),
             stood=int(rng.choice([0, 14, 15, rng.integers(0, 200)])))
    if rng.random() < 0.25:                                           # the bend of a left turn, rolling: the rare branch, drawn on purpose
        s.update(H=1, T=1, G=0, L=1, b=float(rng.uniform(2.0, 6.0)), v=float(rng.uniform(1.0, 4.5)), bend=int(rng.integers(2, 8)),
                 commit=int(rng.choice([0, 0, 0, 3])), a=float(rng.choice([99.0, 99.0, rng.uniform(0, 9)])))
    K = CONST                                                         # exact ties: path offsets and plan speeds are quantised in the agent
    for key, values in (("b", (K["BEND_M"],)), ("v", (K["START_BELOW"], 0.5, 0.3, K["ROLL_YIELD_BELOW"])), ("own", (0.5, K["COMMIT_SPEED"], K["START_SPEED"], K["BRAKE_SPEED"])),
                        ("a", (K["GAP_S"],)), ("pm", (K["GO_VETO"],)), ("p", (K["START_P"], K["STAY_P"])), ("margin", (0.0,))):
        if rng.random() < 0.08: s[key] = float(rng.choice(values))
    return s


def demo(n: int = 20000) -> None:
    rng, block, seen = np.random.default_rng(0), JunctionWSP(), {}
    for k in range(n):
        s = random_state(rng); want, got = reference(s), block.step(s)
        bad = [key for key in got if (abs(got[key] - want[key]) > 1e-6 if key == "speed" else int(got[key]) != int(want[key]))]
        assert not bad, (k, bad, {key: (got[key], want[key]) for key in bad}, s)
        seen[want["act"]] = seen.get(want["act"], 0) + 1
        for key in ("gap_hold", "head_yield", "cross_go"): seen[key] = seen.get(key, 0) + want[key]
    assert min(seen.get(a, 0) for a in (PLAN, ZERO, COMMIT, LAUNCH)) > 100 and min(seen[k] for k in ("gap_hold", "head_yield", "cross_go")) > 50, seen
    print(f"junction_wsp: block == reference on {n} random states; actions and flags seen: {seen}; {block.w['w1'].shape[0]} hidden units, {PASSES} passes")


if __name__ == "__main__":
    demo()
