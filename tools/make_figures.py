"""README figures, drawn from assets/fig_data.json (the numbers behind every figure: scores, per-route scores of the two result
zips, held-out AUCs, one recorded stand, the cell's timer constants read from the shipped weights, one launch).

    python tools/make_figures.py          # -> assets/fig_*_{light,dark}.png
Each figure is written for a light and a dark page."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = json.load(open(f"{ROOT}/assets/fig_data.json"))
MODES = {"light": dict(bg="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2", blue="#257de0", orange="#f47230", mute="#c2c2c2", none="#efefef",
                       ramp=["#84b9f3", "#519ced", "#2370cd", "#0f4a96", "#0e3d7e"], light_blue="#9dc8f7"),
         "dark": dict(bg="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030", axis="#474747", blue="#338ced", orange="#e76624", mute="#5a5a5a", none="#383838",
                      ramp=["#1757ac", "#2370cd", "#519ced", "#84b9f3", "#cce3fd"], light_blue="#1b64be")}
GOOD, CRITICAL = "#0aac23", "#dc3c3d"
FAMILIES = (("Junction turns and flows", ("junction", "enterflow", "takingpriority", "runningredlight", "blockedintersection")),
            ("Obstacle passes", ("accident", "construction", "parkedobstacle", "opensdoor", "hazardatsidelane")),
            ("Pedestrians and cyclists", ("pedestrian", "dynamicobject", "bicycle")),
            ("Lights and signs", ("encounterredlight", "encounterstopsign")),
            ("Cut-ins and braking", ("",)))


def style(ax, c, grid="x"):
    ax.set_facecolor(c["bg"])
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(colors=c["ink2"], length=0, labelsize=9)
    if grid: ax.grid(axis=grid, color=c["grid"], linewidth=0.8); ax.set_axisbelow(True)


def hbar(ax, y, value, colour, height):
    """A bar from 0: square at the baseline, rounded at the data end."""
    fig = ax.figure; (x0, y0), (x1, y1) = ax.transData.transform([(0, 0), (1, 1)])
    r = 4.0 * fig.dpi / 100.0 / abs(x1 - x0)          # 4 px in x data units
    ax.add_patch(FancyBboxPatch((0, y - height / 2), value, height, boxstyle=f"round,pad=0,rounding_size={r}", mutation_aspect=abs(x1 - x0) / abs(y1 - y0), fc=colour, ec="none"))
    ax.add_patch(Rectangle((0, y - height / 2), min(2 * r, value / 2), height, fc=colour, ec=colour, lw=0.6))


def save(fig, name, mode, c):
    fig.savefig(f"{ROOT}/assets/{name}_{mode}.png", dpi=200, facecolor=c["bg"]); plt.close(fig)


def scores(mode, c):
    fig, ax = plt.subplots(figsize=(9, 2.5)); fig.subplots_adjust(left=0.33, right=0.96, top=0.86, bottom=0.2); style(ax, c)
    ax.set_xlim(0, 100); ax.set_ylim(-0.6, 2.6); ax.set_yticks([]); ax.set_xticks([0, 25, 50, 75, 100])
    for i, s in enumerate(reversed(D["scores"])):
        hbar(ax, i, s["score"], c["mute"] if "baseline" in s["name"] else c["blue"], 0.42)
        ax.text(s["score"] - 1.2, i, f"{s['score']:.2f}", ha="right", va="center", color="#ffffff" if "baseline" not in s["name"] else c["ink"], fontsize=11, fontweight="bold")
        ax.text(-2, i + 0.13, s["name"], ha="right", va="center", color=c["ink"], fontsize=10.5); ax.text(-2, i - 0.2, s["note"], ha="right", va="center", color=c["ink2"], fontsize=8.5)
    ax.set_title("Track 3 score = (CARLA-F NCR + B2D-C DS) / 2 − speed error", loc="left", color=c["ink2"], fontsize=9.5, x=-0.48)
    save(fig, "fig_scores", mode, c)


def problem(mode, c):
    P = D["problem"]["looks"]; t = np.array([p["t"] for p in P]); t0 = t[0]; x = t - t0
    fig = plt.figure(figsize=(10, 3.7)); fig.patch.set_facecolor(c["bg"])
    fig.text(0.02, 0.92, "107 s at one junction: the answer is in the history, not in the frame", color=c["ink"], fontsize=12.5, fontweight="bold")
    ai = fig.add_axes([0.02, 0.14, 0.27, 0.62]); im = plt.imread(f"{ROOT}/assets/fig_problem_frame.jpg"); ai.imshow(im[: int(im.shape[0] * 0.7)]); ai.axis("off")
    ai.set_title("One frame of this stand:\ngo, or wait?", color=c["ink"], fontsize=10.5, loc="left")
    a1 = fig.add_axes([0.33, 0.68, 0.65, 0.09]); a2 = fig.add_axes([0.33, 0.47, 0.65, 0.09], sharex=a1); a3 = fig.add_axes([0.33, 0.14, 0.65, 0.22], sharex=a1)
    for a in (a1, a2, a3): style(a, c, grid=None)
    for a in (a1, a2): a.set_yticks([]); a.set_ylim(0, 1); plt.setp(a.get_xticklabels(), visible=False)
    w = 0.25
    for p, xi in zip(P, x):
        a1.add_patch(Rectangle((xi, 0.1), w, 0.8, fc=CRITICAL if p["meets"] else GOOD, ec="none"))
        if p["plan_go"]: a2.add_patch(Rectangle((xi, 0.1), w * 0.8, 0.8, fc=c["orange"], ec="none"))
    n, m, g = len(P), sum(p["meets"] for p in P), sum(p["plan_go"] for p in P)
    key = dict(loc="lower right", bbox_to_anchor=(1.0, 0.98), frameon=False, fontsize=8.5, labelcolor=c["ink2"], handlelength=0.9, handleheight=0.9, handletextpad=0.4, columnspacing=1.2, borderaxespad=0, borderpad=0)
    a1.set_title("Ground truth: would a start now meet a car within 4 s?", loc="left", color=c["ink"], fontsize=9)
    a1.legend(handles=[Rectangle((0, 0), 1, 1, fc=CRITICAL, label=f"yes, {m} of {n} looks"), Rectangle((0, 0), 1, 1, fc=GOOD, label="no")], ncol=2, **key)
    a2.set_title("The frozen policy's plan, frame by frame", loc="left", color=c["ink"], fontsize=9)
    a2.legend(handles=[Rectangle((0, 0), 1, 1, fc=c["orange"], label=f"go: {g} looks, {sum(p['plan_go'] and p['meets'] for p in P)} of them into a car")], **key)
    a3.plot(x, [p["p_meet"] for p in P], color=c["blue"], lw=2, solid_capstyle="round"); a3.axhline(0.3, color=c["axis"], lw=1)
    a3.text(1.0, 0.25, "hold above 0.30", ha="left", va="top", color=c["ink2"], fontsize=8.5)
    a3.set_ylim(0, 0.7); a3.set_yticks([0, 0.3, 0.6]); a3.set_xlabel("seconds into the stand", color=c["ink2"], fontsize=9); a3.set_xlim(0, x[-1] + w)
    a3.set_title("The memory head: P(a start now meets a road user within 4 s), above its hold line on every look", loc="left", color=c["ink"], fontsize=9)
    for a in (a1, a2, a3): a.axvline(D["problem"]["frame_t"] - t0, color=c["ink"], lw=1)
    a3.text(D["problem"]["frame_t"] - t0 - 1.0, 0.66, "the frame on the left", ha="right", va="top", color=c["ink"], fontsize=8.5)
    save(fig, "fig_problem", mode, c)


def auc(mode, c):
    fig, ax = plt.subplots(figsize=(9, 2.4)); fig.subplots_adjust(left=0.44, right=0.95, top=0.8, bottom=0.2); style(ax, c)
    ax.set_xlim(0.5, 1.0); ax.set_ylim(-0.6, 2.6); ax.set_yticks([]); ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0]); ax.set_xticklabels(["0.5\nchance", "0.6", "0.7", "0.8", "0.9", "1.0"])
    for i, q in enumerate(reversed(D["auc"])):
        ax.plot([q["token"], q["head"]], [i, i], color=c["light_blue"], lw=3, solid_capstyle="round", zorder=2)
        ax.scatter([q["token"]], [i], s=90, color=c["light_blue"], edgecolors=c["bg"], linewidths=2, zorder=3); ax.scatter([q["head"]], [i], s=90, color=c["blue"], edgecolors=c["bg"], linewidths=2, zorder=3)
        ax.text(q["token"] - 0.012, i, f"{q['token']:.3f}", ha="right", va="center", color=c["ink2"], fontsize=9.5); ax.text(q["head"] + 0.012, i, f"{q['head']:.3f}", ha="left", va="center", color=c["ink"], fontsize=10.5, fontweight="bold")
        ax.text(0.488, i, q["q"], ha="right", va="center", color=c["ink"], fontsize=10)
    ax.scatter([], [], s=70, color=c["light_blue"], label="the released policy's own mode token"); ax.scatter([], [], s=70, color=c["blue"], label="CMM head")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.78, 1.0), ncol=2, frameon=False, fontsize=9.5, labelcolor=c["ink2"], handletextpad=0.3, columnspacing=1.5)
    ax.set_xlabel("AUC on held-out expert routes", color=c["ink2"], fontsize=9)
    save(fig, "fig_auc", mode, c)


def clocks(mode, c):
    fig = plt.figure(figsize=(10, 3.4)); fig.patch.set_facecolor(c["bg"])
    a = fig.add_axes([0.06, 0.17, 0.36, 0.62]); style(a, c, grid="y")
    tau = np.array(D["timers"]["output"] + D["timers"]["input"]); bins = np.logspace(np.log10(0.2), np.log10(200), 16)
    h, _ = np.histogram(tau, bins); a.bar(np.sqrt(bins[:-1] * bins[1:]), h, width=np.diff(bins) * 0.82, color=c["blue"], ec="none")
    a.set_xscale("log"); a.set_xticks([0.25, 1, 4, 16, 64]); a.set_xticklabels(["0.25 s", "1 s", "4 s", "16 s", "64 s"]); a.minorticks_off(); a.axvline(4, color=c["axis"], lw=1)
    a.text(4.4, h.max() * 0.93, "beyond the 4 s\nsliding window", color=c["ink2"], fontsize=8.5, va="top")
    a.set_title(f"The cell's {len(tau)} leaky timers", loc="left", color=c["ink"], fontsize=11, fontweight="bold", pad=18)
    a.text(0, 1.03, f"time constant of each synchronised neuron pair, {tau.min():.2f} s to {tau.max():.0f} s", transform=a.transAxes, color=c["ink2"], fontsize=9)
    L = D["launch"]["looks"]; go = next(p["t"] for p in L if p["t"] > 0 and p["v"] >= 0.5); L = [p for p in L if p["t"] <= go]; t = np.array([p["t"] for p in L])
    b0 = fig.add_axes([0.50, 0.66, 0.47, 0.06]); b1 = fig.add_axes([0.50, 0.42, 0.47, 0.15], sharex=b0); b2 = fig.add_axes([0.50, 0.17, 0.47, 0.15], sharex=b0)
    for b in (b0, b1, b2): style(b, c, grid=None); b.axvline(go, color=c["ink"], lw=1)
    for p in L[:-1]: b0.add_patch(Rectangle((p["t"], 0.1), 0.25, 0.8, fc=GOOD if p["green"] else CRITICAL, ec="none"))
    b0.set_ylim(0, 1); b0.set_yticks([]); b0.set_title("the light, from the simulator log: red, then green", loc="left", color=c["ink2"], fontsize=9, pad=3)
    b1.plot(t, [p["p25"] for p in L], color=c["blue"], lw=2, solid_capstyle="round"); b1.axhline(0.6, color=c["axis"], lw=1); b1.set_ylim(0, 1.05); b1.set_yticks([0, 0.6, 1])
    b1.set_title("launch answer, P(launch within 2.5 s)", loc="left", color=c["ink2"], fontsize=9, pad=3)
    b2.plot(t[:-1], [p["clock"] for p in L[:-1]], color=c["blue"], lw=2, solid_capstyle="round"); b2.axhline(2.0, color=c["axis"], lw=1); b2.set_ylim(0, 3.3); b2.set_yticks([0, 2])
    b2.set_title("launch clock: the answer summed over time, due above 2.0", loc="left", color=c["ink2"], fontsize=9, pad=3)
    for b in (b0, b1): plt.setp(b.get_xticklabels(), visible=False)
    b2.set_xlabel("seconds from the green", color=c["ink2"], fontsize=9); b2.set_xlim(t[0], go + 0.7); b2.text(go + 0.08, 3.1, "start", ha="left", va="top", color=c["ink"], fontsize=9)
    fig.text(0.50, 0.855, "At a green light the clock needs 1.5 s, then go", color=c["ink"], fontsize=11, fontweight="bold")
    save(fig, "fig_clocks", mode, c)


def routes(mode, c):
    fam = lambda t: next(n for n, keys in FAMILIES if any(k in t for k in keys))
    R = sorted(D["routes"], key=lambda r: ([n for n, _ in FAMILIES].index(fam(r["type"])), r["route"]))
    fig, ax = plt.subplots(figsize=(10, 2.5)); fig.subplots_adjust(left=0.23, right=0.985, top=0.8, bottom=0.3); style(ax, c, grid=None)
    xs, x, prev = [], 0.0, None
    for r in R:
        x += 0.6 if prev not in (None, fam(r["type"])) else 0.0; xs.append(x); x += 1.0; prev = fam(r["type"])
    tile = lambda lost: c["none"] if lost < 0.5 else c["ramp"][min(int(lost / 16), 4)]
    for row, key in ((1, "v30"), (0, "x10")):
        for r, xi in zip(R, xs): ax.add_patch(FancyBboxPatch((xi + 0.06, row + 0.08), 0.88, 0.84, boxstyle="round,pad=0,rounding_size=0.12", fc=tile(100 - r[key]), ec="none"))
        s = [r[key] for r in R]; ax.text(-0.8, row + 0.62, "Submitted, v30" if key == "v30" else "This repository, x10", ha="right", va="center", color=c["ink"], fontsize=10)
        ax.text(-0.8, row + 0.28, f"DS {np.mean(s):.2f} · {sum(v < 99.9 for v in s)} routes below 100", ha="right", va="center", color=c["ink2"], fontsize=8.5)
    for n, _ in FAMILIES:
        ix = [xi for r, xi in zip(R, xs) if fam(r["type"]) == n]
        if ix: ax.text((ix[0] + ix[-1] + 1) / 2, -0.18, n.replace(" and ", "\nand ", 1) if len(ix) < 9 else n, ha="center", va="top", color=c["ink2"], fontsize=8.5)
    for k, lab in enumerate(("full score", "1–15 lost", "16–31", "32–47", "48–63", "64 or more")):
        ax.add_patch(FancyBboxPatch((k * 6.2, 2.38), 0.8, 0.5, boxstyle="round,pad=0,rounding_size=0.1", fc=c["none"] if k == 0 else c["ramp"][k - 1], ec="none", clip_on=False)); ax.text(k * 6.2 + 1.1, 2.63, lab, va="center", color=c["ink2"], fontsize=8.5)
    ax.set_xlim(0, xs[-1] + 1); ax.set_ylim(-0.1, 2.1); ax.set_xticks([]); ax.set_yticks([])
    save(fig, "fig_routes", mode, c)


def generalization(mode, c):
    O = D["ood"]; fig = plt.figure(figsize=(10, 3.9)); fig.patch.set_facecolor(c["bg"])
    a = fig.add_axes([0.215, 0.11, 0.37, 0.66]); style(a, c); F = O["families"][::-1]
    a.set_xlim(0, 100); a.set_ylim(-0.6, len(F) - 0.4); a.set_yticks([]); a.set_xticks([0, 25, 50, 75, 100])
    for i, f in enumerate(F):
        for dy, key, col in ((0.19, "track", c["light_blue"]), (-0.19, "nontrack", c["blue"])):
            hbar(a, i + dy, f[key], col, 0.32)
            a.text(f[key] + 1.5, i + dy, f"{f[key]:.1f}", ha="left", va="center", color=c["ink"] if key == "nontrack" else c["ink2"], fontsize=9, fontweight="bold" if key == "nontrack" else "normal", clip_on=False)
        a.text(-2, i + 0.14, f["name"], ha="right", va="center", color=c["ink"], fontsize=10); a.text(-2, i - 0.2, f"{f['track_n']} and {f['nontrack_n']} routes", ha="right", va="center", color=c["ink2"], fontsize=8.5)
    b = fig.add_axes([0.745, 0.11, 0.2, 0.66]); style(b, c); G = O["conditions"][::-1]
    b.set_xlim(0, 100); b.set_ylim(-0.6, len(G) - 0.4); b.set_yticks([]); b.set_xticks([0, 50, 100])
    for i, g in enumerate(G):
        for dy, (name, value, n) in ((0.19, g["a"]), (-0.19, g["b"])):
            hbar(b, i + dy, value, c["blue"], 0.32); b.text(value + 3, i + dy, f"{value:.1f}", ha="left", va="center", color=c["ink"], fontsize=9, clip_on=False)
            b.text(-4, i + dy, f"{name} ({n})", ha="right", va="center", color=c["ink2"], fontsize=9)
    fig.text(0.02, 0.925, f"The same build on {O['nontrack_routes']} routes it was never tuned on", color=c["ink"], fontsize=12.5, fontweight="bold")
    for x, col, lab in ((0.02, c["light_blue"], f"the track's {O['track_routes']} routes, mean of {O['track_runs']} runs"), (0.30, c["blue"], f"{O['nontrack_routes']} other routes, one run")):
        fig.patches.append(FancyBboxPatch((x, 0.842), 0.016, 0.034, boxstyle="round,pad=0,rounding_size=0.004", transform=fig.transFigure, fc=col, ec="none")); fig.text(x + 0.022, 0.859, lab, va="center", color=c["ink2"], fontsize=9.5)
    fig.text(0.945, 0.859, f"the {O['nontrack_routes']} routes by condition (routes)", ha="right", va="center", color=c["ink2"], fontsize=9.5)
    a.set_xlabel("B2D-C driving score", color=c["ink2"], fontsize=9); b.set_xlabel("driving score", color=c["ink2"], fontsize=9)
    save(fig, "fig_generalization", mode, c)


def losses(mode, c):
    O = D["losses"]; R = sorted(O["rows"], key=lambda r: r["points"]); n = O["routes"]
    fig, ax = plt.subplots(figsize=(10, 2.9)); fig.subplots_adjust(left=0.44, right=0.9, top=0.8, bottom=0.17); style(ax, c)
    ax.set_xlim(0, 5); ax.set_ylim(-0.6, len(R) - 0.4); ax.set_yticks([]); ax.set_xticks(range(6))
    for i, r in enumerate(R):
        hbar(ax, i, r["points"] / n, c["mute"] if r["name"].startswith("Other") else c["blue"], 0.5)
        ax.text(r["points"] / n + 0.07, i, f"{r['points'] / n:.1f}", ha="left", va="center", color=c["ink"], fontsize=10, fontweight="bold")
        ax.text(r["points"] / n + 0.42, i, f"{r['drives']} drives", ha="left", va="center", color=c["ink2"], fontsize=9); ax.text(-0.07, i, r["name"], ha="right", va="center", color=c["ink"], fontsize=10)
    fig.text(0.02, 0.9, f"Where the {sum(r['points'] for r in R) / n:.1f} lost points go on the {n} routes", color=c["ink"], fontsize=12.5, fontweight="bold")
    ax.set_xlabel("points of mean driving score lost, by cause", color=c["ink2"], fontsize=9)
    save(fig, "fig_losses", mode, c)


def robustness(mode, c):
    S, T = D["stress"], D["loto"]; fig = plt.figure(figsize=(10, 3.9)); fig.patch.set_facecolor(c["bg"])
    a = fig.add_axes([0.2, 0.12, 0.33, 0.64]); style(a, c); R = sorted(S["rows"], key=lambda r: r["launch"])
    a.set_xlim(0, 40); a.set_ylim(-0.6, len(R) - 0.4); a.set_yticks([]); a.set_xticks([0, 10, 20, 30, 40]); a.set_xticklabels(["0", "10 %", "20 %", "30 %", "40 %"])
    for i, r in enumerate(R):
        for dy, key, col in ((0.19, "busy", c["light_blue"]), (-0.19, "launch", c["blue"])): hbar(a, i + dy, r[key], col, 0.32)
        a.text(r["launch"] + 0.8, i - 0.19, f"{r['launch']:.0f}", ha="left", va="center", color=c["ink"], fontsize=8.5); a.text(r["busy"] + 0.8, i + 0.19, f"{r['busy']:.0f}", ha="left", va="center", color=c["ink2"], fontsize=8.5)
        a.text(-0.8, i, r["name"], ha="right", va="center", color=c["ink"], fontsize=9.5)
    b = fig.add_axes([0.66, 0.12, 0.3, 0.64]); style(b, c); T = T[::-1]
    b.set_xlim(0.8, 1.0); b.set_ylim(-0.6, len(T) - 0.4); b.set_yticks([]); b.set_xticks([0.8, 0.85, 0.9, 0.95, 1.0])
    for i, t in enumerate(T):
        b.plot([min(t["token"], t["unseen"]), max(t["seen"], t["unseen"])], [i, i], color=c["grid"], lw=3, solid_capstyle="round", zorder=2)
        for key, col, z in (("token", c["mute"], 3), ("seen", c["light_blue"], 4), ("unseen", c["blue"], 5)): b.scatter([t[key]], [i], s=80, color=col, edgecolors=c["bg"], linewidths=2, zorder=z)
        b.text(0.795, i, f"{t['town']}", ha="right", va="center", color=c["ink"], fontsize=9.5); b.text(t["unseen"], i + 0.33, f"{t['unseen']:.3f}", ha="center", va="center", color=c["ink"], fontsize=8.5)
    fig.text(0.02, 0.925, "Faulty cameras and unseen towns, tested on recordings", color=c["ink"], fontsize=12.5, fontweight="bold")
    for x, col, lab in ((0.02, c["light_blue"], '"busy" answer flips'), (0.19, c["blue"], "launch answer flips")):
        fig.patches.append(FancyBboxPatch((x, 0.826), 0.016, 0.034, boxstyle="round,pad=0,rounding_size=0.004", transform=fig.transFigure, fc=col, ec="none")); fig.text(x + 0.022, 0.843, lab, va="center", color=c["ink2"], fontsize=9)
    for x, col, lab in ((0.6, c["mute"], "policy's own token"), (0.745, c["light_blue"], "town seen"), (0.845, c["blue"], "town held out")):
        fig.patches.append(FancyBboxPatch((x, 0.826), 0.016, 0.034, boxstyle="round,pad=0,rounding_size=0.008", transform=fig.transFigure, fc=col, ec="none")); fig.text(x + 0.022, 0.843, lab, va="center", color=c["ink2"], fontsize=9)
    a.set_xlabel(f"share of {S['looks']:,} stand looks of {S['drives']} junction drives", color=c["ink2"], fontsize=9); b.set_xlabel("AUC of the launch answer on that town's routes", color=c["ink2"], fontsize=9)
    save(fig, "fig_robustness", mode, c)


def scenes(mode, c):
    """Two tile matrices: routes (rows) under each setting (columns); the first column is the route file as the benchmark ships it."""
    short = {"signalizedjunctionleftturn": "left turn, signal", "nonsignalizedjunctionleftturn": "left turn, no signal", "nonsignalizedjunctionrightturn": "right turn, no signal",
             "signalizedjunctionrightturn": "right turn, signal", "signalizedjunctionleftturnenterflow": "left into a flow, signal", "nonsignalizedjunctionleftturnenterflow": "left into a flow",
             "oppositevehiclerunningredlight": "red-light runner", "constructionobstacletwoways": "work zone, two-way", "parkedobstacle": "parked car", "pedestriancrossing": "pedestrians",
             "vanillasignalizedturnencounterredlight": "red light"}
    names = {"nominal": "as\nshipped", "flow_slow_dense": "slower\ndenser", "flow_fast_dense": "faster\ndenser", "flow_fast_sparse": "faster\nsparser", "flow_slow_sparse": "slower\nsparser",
             "clear_noon": "clear\nnoon", "low_sun": "low\nsun", "hard_rain": "hard\nrain", "dense_fog": "dense\nfog", "night_clear": "clear\nnight", "night_storm_fog": "night,\nstorm, fog"}
    tile = lambda lost: c["none"] if lost < 0.5 else c["ramp"][min(int(lost / 16), 4)]
    ink = lambda lost: c["ink2"] if lost < 0.5 else ("#ffffff" if lost >= 16 else "#191919") if mode == "light" else ("#191919" if lost >= 48 else "#ffffff")
    fig = plt.figure(figsize=(10, 4.4)); fig.patch.set_facecolor(c["bg"])
    for key, box, title in (("flow", [0.2, 0.05, 0.27, 0.66], "Traffic changed, 6 junction routes"), ("weather", [0.625, 0.05, 0.365, 0.66], "Weather and light changed, 8 routes")):
        S = D["scenes"][key]; ax = fig.add_axes(box); style(ax, c, grid=None); n, top = len(S["routes"]), 8.0
        R = [r for r in S["rows"] if any(v is not None for v in r["ds"])]          # only the settings that were driven
        for j, r in enumerate(R):
            for i, v in enumerate(r["ds"]):
                if v is None: continue
                ax.add_patch(FancyBboxPatch((j + 0.05, top - 1 - i + 0.08), 0.9, 0.84, boxstyle="round,pad=0,rounding_size=0.1", fc=tile(100 - v), ec="none"))
                ax.text(j + 0.5, top - 1 - i + 0.5, f"{v:.0f}", ha="center", va="center", fontsize=8.5, color=ink(100 - v))
            got = [v for v in r["ds"] if v is not None]
            ax.text(j + 0.5, top + 0.12, names[r["setting"]], ha="center", va="bottom", color=c["ink"] if j == 0 else c["ink2"], fontsize=8.5, linespacing=0.95, fontweight="bold" if j == 0 else "normal")
            if len(got) == n: ax.text(j + 0.5, top - n - 0.55, f"{np.mean(got):.0f}", ha="center", va="center", color=c["ink"], fontsize=9.5, fontweight="bold")
        for i, r in enumerate(S["routes"]): ax.text(-0.15, top - 1 - i + 0.5, short[r["type"]], ha="right", va="center", color=c["ink2"], fontsize=9)
        ax.text(-0.15, top - n - 0.55, "mean", ha="right", va="center", color=c["ink"], fontsize=9.5, fontweight="bold")
        ax.set_xlim(0, len(S["rows"])); ax.set_ylim(-1.0, top); ax.set_xticks([]); ax.set_yticks([]); fig.text(box[0] - 0.18 if key == "flow" else box[0] - 0.135, 0.855, title, color=c["ink2"], fontsize=9.5)
    fig.text(0.02, 0.93, "The same routes in different scenes: driving score of each drive", color=c["ink"], fontsize=12.5, fontweight="bold")
    save(fig, "fig_scenes", mode, c)


if __name__ == "__main__":
    for mode, c in MODES.items():
        for f in (scores, problem, auc, clocks, routes) + tuple(f for k, f in (("ood", generalization), ("losses", losses), ("scenes", scenes), ("stress", robustness)) if k in D): f(mode, c)
    print("figures written to assets/")
