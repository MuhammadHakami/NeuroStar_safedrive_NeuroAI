"""README figures: a scene of a recorded drive with the temporal decision head's logged answers drawn under it.

    python tools/make_gifs.py <run dir> <route number> <first step> <last step> <out.gif> ["title"]
    python tools/make_gifs.py problem <run dir>          # the problem figure as a clip, from assets/fig_data.json and the run's frames
The run must have been driven with SAFEDRIVE_SAVE_RAW=2 (front frame of every tick in <drive>/raw/, the drive log in debug.jsonl).
Nothing is added to the picture but what the agent logged on that tick: the head's two answers the start is decided on
(p_start[2] = launch within 1 s, p_start[9] = a start now meets a road user within 4 s), the ego's speed, and which layer held it.
One frame per look of the head (0.25 s), played at 2 x."""
import glob, json, sys
from PIL import Image, ImageDraw, ImageFont

W, H, PANEL, SPAN = 416, 208, 92, 60          # frame size, panel height, looks shown in the strip (15 s)
RED, GREEN, GREY, WHITE, BG = (226, 74, 74), (64, 190, 110), (120, 126, 134), (236, 238, 240), (22, 24, 28)
HOLDS = (("head_yield", "HOLD  memory head: a start now would meet a road user"), ("gap_hold", "HOLD  arrival gate"), ("gate_hold", "HOLD  arrival gate"),
         ("red", "HOLD  red light"), ("pass_hold", "HOLD  pass gate"), ("cross_cam", "HOLD  side cameras"))


def font(size):
    try: return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
    except OSError: return ImageFont.load_default()


def state(r):
    if abs(r["v"]) >= 0.5: return "DRIVE  %.1f m/s" % abs(r["v"]), GREEN
    for key, text in HOLDS:
        if r.get(key): return text, RED
    return ("HOLD  memory head: no launch yet" if r["p_start"][2] < 0.6 else "START"), (RED if r["p_start"][2] < 0.6 else GREEN)


def main(run, route, a, b, out, title=""):
    d = glob.glob(f"{run}/b2d_c/viz/bench2drive_{route}_*/*/")[0]
    rows = {r["step"]: r for r in map(json.loads, open(d + "debug.jsonl"))}
    looks = [s for s in range(a - a % 5, b + 1, 5) if s in rows and "p_start" in rows[s]]
    f1, f2, frames = font(12), font(10), []
    for n, s in enumerate(looks):
        r = rows[s]; im = Image.new("RGB", (W, H + PANEL), BG); im.paste(Image.open(d + f"raw/{s:05d}.jpg").convert("RGB").resize((W, H), Image.LANCZOS), (0, 0))
        g = ImageDraw.Draw(im); text, colour = state(r)
        g.rectangle((0, H, W, H + 18), fill=colour); g.text((6, H + 2), text, font=f1, fill=(255, 255, 255))
        g.text((6, 4), f"{title}   t = {s / 20:.1f} s", font=f1, fill=WHITE, stroke_width=2, stroke_fill=(0, 0, 0))
        x0, y0, x1, y1 = 6, H + 24, W - 150, H + PANEL - 6          # the strip: the last SPAN looks
        g.rectangle((x0, y0, x1, y1), outline=GREY)
        for thr, c in ((0.3, RED), (0.6, GREEN)):
            y = y1 - thr * (y1 - y0); [g.line((x, y, x + 3, y), fill=c) for x in range(x0, x1, 8)]
        hist = looks[max(0, n - SPAN + 1):n + 1]
        for k, c in ((9, RED), (2, GREEN)):
            pts = [(x1 - (len(hist) - 1 - i) * (x1 - x0) / (SPAN - 1), y1 - rows[q]["p_start"][k] * (y1 - y0)) for i, q in enumerate(hist)]
            if len(pts) > 1: g.line(pts, fill=c, width=2)
        g.text((x1 + 8, y0), "P(meets a road user ≤ 4 s)", font=f2, fill=RED); g.text((x1 + 8, y0 + 12), "  %.2f   hold above 0.30" % r["p_start"][9], font=f2, fill=WHITE)
        g.text((x1 + 8, y0 + 30), "P(launch ≤ 1 s)", font=f2, fill=GREEN); g.text((x1 + 8, y0 + 42), "  %.2f   start above 0.60" % r["p_start"][2], font=f2, fill=WHITE)
        frames.append(im.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=125, loop=0, optimize=True)
    print(out, len(frames), "frames")


def small(path, held, size=(430, 150), keep=0.7):
    """A front frame at the clip's size, int16; keep: the share of its height from the top that is shown (0.7 cuts the bonnet off). A pixel that hardly changed since the frame before (`held`) is kept as it
    was, so that camera noise is not stored in the gif."""
    import numpy as np
    im = Image.open(path).convert("RGB"); im = np.asarray(im.crop((0, 0, im.width, int(im.height * keep))).resize(size, Image.LANCZOS)).astype(np.int16)
    if held is not None: same = np.abs(im - held).max(-1) < 8; im[same] = held[same]
    return im


def save_gif(frames, out, ms, colours=128):
    """RGB arrays -> one gif through ffmpeg: one palette for all frames, and a pixel that did not change is not stored again."""
    import os, subprocess
    h, w = frames[0].shape[:2]
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(1000 / ms), "-i", "-", "-filter_complex",
                    f"split[a][b];[a]palettegen=max_colors={colours}:stats_mode=full[p];[b][p]paletteuse=dither=none", out], input=b"".join(f.tobytes() for f in frames), check=True)
    print(out, len(frames), "frames,", os.path.getsize(out) // 1024, "KB")


def problem(run, first=1540, last=4235):
    """The problem figure as a clip, assets/gifs/problem_{light,dark}.gif: the stand of assets/fig_data.json with the drive up to it and away
    from it. Left the front frame of each look, right the stand's three rows and the ego's speed, with a cursor at that look.
    Every look while the car drives, every second one while it stands, 3 to 6 x real time."""
    import numpy as np, matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    import make_figures as MF
    P = {round(p["t"] * 20): p for p in MF.D["problem"]["looks"]}; s0, s1 = min(P), max(P); w = 0.25
    d = glob.glob(f"{run}/b2d_c/viz/bench2drive_{MF.D['problem']['route']}_*/*/")[0]; rows = {r["step"]: r for r in map(json.loads, open(d + "debug.jsonl"))}
    looks = [s for s in range(first, last + 1, 5) if s in rows]; x = lambda s: (s - s0) / 20
    assert all(abs(rows[s]["p_start"][9] - p["p_meet"]) < 0.011 for s, p in P.items()), "this run is not the one of fig_data.json"
    n, m, g, gm = len(P), sum(p["meets"] for p in P.values()), sum(p["plan_go"] for p in P.values()), sum(p["plan_go"] and p["meets"] for p in P.values())
    for mode, c in MF.MODES.items():
        fig = plt.figure(figsize=(10, 4.3), dpi=100); fig.patch.set_facecolor(c["bg"])
        fig.text(0.02, 0.925, f"{(s1 - s0) / 20:.0f} s at one junction: the answer is in the history, not in the frame", color=c["ink"], fontsize=12.5, fontweight="bold")
        ai = fig.add_axes([0.02, 0.44, 0.43, 0.40]); ai.axis("off"); shot = ai.imshow(np.zeros((150, 430, 3), np.uint8), interpolation="nearest"); held = None
        clock = fig.text(0.02, 0.385, "", color=c["ink"], fontsize=10.5, fontweight="bold")
        chips = [(fig.patches.append(Rectangle((0.02, y), 0.012, 0.035, transform=fig.transFigure, fc=c["bg"], ec="none")) or fig.patches[-1], fig.text(0.04, y + 0.006, "", color=c["ink"], fontsize=9.5)) for y in (0.30, 0.235, 0.17)]
        a1, a2, a3, a4 = (fig.add_axes([0.50, y, 0.48, h]) for y, h in ((0.72, 0.07), (0.55, 0.07), (0.30, 0.15), (0.11, 0.08)))
        for a in (a1, a2, a3, a4): MF.style(a, c, grid=None); a.set_xlim(x(first), x(last) + w)
        for a in (a1, a2): a.set_yticks([]); a.set_ylim(0, 1)
        for a in (a1, a2, a3): plt.setp(a.get_xticklabels(), visible=False)
        for s, p in P.items():
            a1.add_patch(Rectangle((x(s), 0.1), w, 0.8, fc=MF.CRITICAL if p["meets"] else MF.GOOD, ec="none"))
            if p["plan_go"]: a2.add_patch(Rectangle((x(s), 0.1), w * 0.8, 0.8, fc=c["orange"], ec="none"))
        a1.set_title(f"Ground truth: a start now meets a car within 4 s on {m} of {n} looks", loc="left", color=c["ink"], fontsize=9)
        a2.set_title(f"The frozen policy's plan: go on {g} looks, {gm} of them into a car", loc="left", color=c["ink"], fontsize=9)
        a3.plot([x(s) for s in looks], [rows[s]["p_start"][9] for s in looks], color=c["blue"], lw=1.8, solid_capstyle="round"); a3.axhline(GO_VETO, color=c["axis"], lw=1)
        a3.set_ylim(0, 1); a3.set_yticks([0, GO_VETO, 1]); a3.set_title("Memory head: P(a start now meets a road user ≤ 4 s); it holds above 0.30", loc="left", color=c["ink"], fontsize=9)
        a4.fill_between([x(s) for s in looks], [abs(rows[s]["v"]) for s in looks], color=c["mute"], lw=0); a4.set_ylim(0, 9); a4.set_yticks([0, 8])
        a4.set_title("Ego speed, m/s", loc="left", color=c["ink"], fontsize=9); a4.set_xlabel("seconds into the stand", color=c["ink2"], fontsize=9)
        cur = [a.axvline(0, color=c["ink"], lw=1.2) for a in (a1, a2, a3, a4)]; dot, = a3.plot([0], [0], "o", color=c["blue"], ms=6, mec=c["bg"], mew=1.5); frames = []
        for s in (s for s in looks if s not in P or s % 10 == 0):
            r, p = rows[s], P.get(s); held = small(d + f"raw/{s:05d}.jpg", held); shot.set_data(held.astype(np.uint8))
            for l in cur: l.set_xdata([x(s) + w / 2] * 2)
            dot.set_data([x(s) + w / 2], [r["p_start"][9]]); v = abs(r["v"]); clock.set_text(f"t = {s / 20:5.1f} s     " + ("standing" if v < 0.3 else f"driving {v:.1f} m/s"))
            say = (((MF.CRITICAL, "a start now meets a car within 4 s") if p["meets"] else (MF.GOOD, "the road is free for 4 s"),
                    (c["orange"], "frozen policy, this frame: go") if p["plan_go"] else (c["mute"], "frozen policy, this frame: wait"),
                    (c["blue"], f"memory head: hold  ({r['p_start'][9]:.2f})") if r["p_start"][9] > GO_VETO else (c["mute"], f"memory head: free  ({r['p_start'][9]:.2f})"))
                   if p else ((c["bg"], ""),) * 3)
            for (box, text), (colour, words) in zip(chips, say): box.set_facecolor(colour); text.set_text(words)
            fig.canvas.draw(); frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig); save_gif(frames, f"{MF.ROOT}/assets/gifs/problem_{mode}.gif", 90)


GO_VETO = 0.3          # the agent's hold limit on that answer (team_code/agent_track3.py)

if __name__ == "__main__":
    if sys.argv[1] == "problem": problem(sys.argv[2])
    else: main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], *sys.argv[6:7])
