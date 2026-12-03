"""README figures: a scene of a recorded drive with the temporal decision head's logged answers drawn under it.

    python tools/make_gifs.py <run dir> <route number> <first step> <last step> <out.gif> ["title"]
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


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], *sys.argv[6:7])
