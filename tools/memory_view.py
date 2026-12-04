"""README clip of the memory head at work: a recorded drive is replayed through the head's in-car code (StartMemory.step, as
tools/stress_head.py does), and what the cell holds and reads is drawn beside the frame. Analysis only: nothing here is read at
driving time, nothing is trained.

    python tools/memory_view.py cache <run dir> <cache.npz> <route> [...]                               # GPU, from the repository root
    python tools/memory_view.py gif <cache.npz> <run dir> <route> <first step> <last step> <out.gif>    # CPU -> <out>_light.gif, <out>_dark.gif

cache: per look of the head (0.25 s) its answers, the cell's output synchronisation S_t (128 numbers), the read's attention over the
78 tokens, and the score every image token gets on every answer (the token-max read-out takes the strongest token).
gif, three panels: the front frame with the image tokens' scores on "a start now meets a road user within 4 s"; the cell's state on
a map (first two principal components of S_t over all cached looks, coloured by that answer); the two answers the start is decided
on and the launch clock. The run must hold the front frames (SAFEDRIVE_SAVE_RAW=1 or 2).
ponytail: the tele tracks are left empty, as in stress_head.py; the first line per drive says how far the replay is from the car's log."""
import glob, json, os, sys
import numpy as np

GO_VETO, START_P = 0.3, 0.6          # the agent's limits (team_code/agent_track3.py)


def looks_of(drive):
    by = {r["step"]: r for r in (json.loads(l) for l in open(drive + "debug.jsonl") if l.endswith("\n"))}
    return [(s, by[s]) for s in sorted(by) if s % 5 == 0 and "p_start" in by[s] and os.path.exists(f"{drive}raw/{s:05d}.jpg")]


def crop(im): return im[: int(im.shape[0] - (im.shape[0] * 4.8) // 16)]          # the bonnet is cut off, as agent_safedrive.tick does


def cache(run, out, routes):
    import cv2, torch
    from PIL import Image
    sys.path[:0] = ["tools", "tools/probes", "."]
    import finetune_speed_dropout as F, box_tokens as BT
    from safedrive_vla.models.start_memory import StartMemory
    from safedrive_vla.constants import COMMAND_TO_META_COMMAND
    torch.cuda.set_per_process_memory_fraction(0.15); model, proc, cfg = F.load(); model.eval()
    sm = StartMemory(model, proc, os.environ.get("T3_START", "work_dirs/start_memory.pt"), int(cfg.model.world_model.rollout_steps)); net, cap = sm.net, {}
    net.cell.read.return_weights = True
    net.cell.read.register_forward_hook(lambda m, i, o: cap.__setitem__("attn", o[1][0].float().mean(0).cpu().numpy()))      # mean of the 4 heads -> [78]
    out0 = net.out
    def tapped(o, t):
        cap["S"] = o[0].float().cpu().numpy(); cap["tok"] = net.tw(torch.nn.functional.gelu(t[:, net.ts] + net.tq(o)[:, None]))[0].float().cpu().numpy()     # [64, 12]
        return out0(o, t)
    net.out = tapped
    # which part of the frame each of the 4 tiles is: three colour bands -> the tiles' mean colours
    band = np.zeros((359, 1024, 3), np.uint8); band[:, :341, 0] = 255; band[:, 341:683, 1] = 255; band[:, 683:, 2] = 255
    conv = [{"role": "user", "content": [{"type": "text", "text": "x"}, {"type": "image"}]}]
    pv = proc(text=[proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)], images=[Image.fromarray(band)], return_tensors="pt")["pixel_values"]
    tiles = pv.float().mean((2, 3)).numpy(); print("tiles", pv.shape, "strongest colour per tile (0 left band, 1 centre, 2 right):", tiles.argmax(1).tolist(), tiles.round(2).tolist(), flush=True)
    R = {k: [] for k in ("route", "step", "v", "logged", "p", "S", "attn", "tok")}; box = np.zeros((BT.K, 4 * BT.HIST), np.float32)
    for route in routes:
        drive = sorted(glob.glob(f"{run}/b2d_c/viz/bench2drive_{route}_*/*/"))[-1]; L = looks_of(drive); sm.reset(); n0 = len(R["step"])
        for s, r in L:
            im = crop(cv2.cvtColor(cv2.imread(f"{drive}raw/{s:05d}.jpg", cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB))
            meta = r.get("meta") if r.get("meta") in COMMAND_TO_META_COMMAND.values() else "follow_road"
            p, _ = sm.step(Image.fromarray(np.ascontiguousarray(im)), float(abs(r["v"])), next(k for k, m in COMMAND_TO_META_COMMAND.items() if m == meta), box if sm.box else None)
            for k, v in (("route", route), ("step", s), ("v", abs(r["v"])), ("logged", r["p_start"]), ("p", p), ("S", cap["S"]), ("attn", cap["attn"]), ("tok", cap["tok"].astype(np.float16))): R[k].append(v)
        d = np.abs(np.array(R["p"][n0:])[:, 9] - np.array(R["logged"][n0:])[:, 9]).mean()
        print(route, len(L), "looks; replay against the car's log, mean |p9 difference|", round(float(d), 3), flush=True)
        np.savez_compressed(out, tiles=tiles, tau=0.25 / net.cell.cell.synchronizer.r.detach().float().cpu().numpy(), **{k: np.array(v) for k, v in R.items()})     # tau: each timer's time constant, s
    print("CACHE_DONE", out, len(R["step"]), "looks")


def cell_of(k, w, h):
    """Image token k -> (x, y, width, height) of its part of a w x h frame: tokens 0-47 are a 4 x 4 grid on the left, centre and right third,
    tokens 48-63 a 4 x 4 grid on the whole frame (the tiles the policy's vision encoder is given)."""
    tile, row, col = k // 16, (k % 16) // 4, k % 4
    return (col * w / 4, row * h / 4, w / 4, h / 4) if tile == 3 else (tile * w / 3 + col * w / 12, row * h / 4, w / 12, h / 4)


def gif(path, run, route, first, last, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import make_figures as MF, make_gifs as MG
    Z = np.load(path); S = Z["S"].astype(np.float64); mu = S.mean(0); _, sv, Vt = np.linalg.svd(S - mu, full_matrices=False); Y = (S - mu) @ Vt[:2].T; ev = 100 * sv ** 2 / (sv ** 2).sum()
    p9, p2 = Z["p"][:, 9], Z["p"][:, 2]; kind = np.where(p9 > GO_VETO, 0, np.where(p2 > START_P, 1, 2))          # hold / launch / neither, at the agent's limits
    me = np.where((Z["route"] == route) & (Z["step"] >= first) & (Z["step"] <= last))[0]; t = Z["step"][me] / 20; order = np.argsort(Z["tau"]); tau = Z["tau"][order]
    R = ((S[me] - mu) / S.std(0))[:, order].T; win = Z["tok"][me][:, :, 9].astype(np.float32).argmax(1); drive = sorted(glob.glob(f"{run}/b2d_c/viz/bench2drive_{route}_*/*/"))[-1]
    words = ("hold: a start now would meet a road user  (P = %.2f)", "launch  (P = %.2f)", "no launch yet")
    for mode, c in MF.MODES.items():
        tint = (MF.CRITICAL, MF.GOOD, c["mute"]); fig = plt.figure(figsize=(10, 5.6), dpi=100); fig.patch.set_facecolor(c["bg"])
        fig.text(0.02, 0.94, "Inside the memory cell: what it reads in the frame, where its state is, how its timers run", color=c["ink"], fontsize=12.5, fontweight="bold")
        ai = fig.add_axes([0.02, 0.585, 0.43, 0.268]); ai.axis("off"); shot = ai.imshow(np.zeros((150, 430, 3), np.uint8), interpolation="nearest"); held = None
        box = ai.add_patch(Rectangle((0, 0), 1, 1, fill=False, ec="#ffd21f", lw=2)); fig.text(0.02, 0.865, "Front frame; the box is the image token the answer is read from", color=c["ink"], fontsize=9)
        clock = fig.text(0.02, 0.535, "", color=c["ink"], fontsize=10.5, fontweight="bold"); chip = fig.patches.append(Rectangle((0.02, 0.475), 0.012, 0.035, transform=fig.transFigure, fc=c["bg"], ec="none")) or fig.patches[-1]
        say = fig.text(0.04, 0.481, "", color=c["ink"], fontsize=9.5)
        am = fig.add_axes([0.52, 0.455, 0.46, 0.40]); MF.style(am, c, grid=None); am.set_xticks([]); am.set_yticks([])
        for k in (2, 0, 1): am.scatter(Y[kind == k, 0], Y[kind == k, 1], s=3, color=tint[k], alpha=0.45, lw=0)
        am.set_title(f"The cell's state S_t on its two main axes: {len(S):,} looks of {len(set(Z['route']))} drives", loc="left", color=c["ink"], fontsize=9)
        for k, (x0, name) in enumerate(((0.52, "hold"), (0.60, "launch"), (0.70, "neither"))):
            fig.patches.append(Rectangle((x0, 0.415), 0.010, 0.020, transform=fig.transFigure, fc=tint[k], ec="none")); fig.text(x0 + 0.015, 0.416, name, color=c["ink2"], fontsize=8.5)
        fig.text(0.98, 0.416, f"axes: {ev[0]:.0f} % and {ev[1]:.0f} % of the variance", color=c["ink2"], fontsize=8.5, ha="right")
        trail, = am.plot([], [], color=c["ink"], lw=1.2); dot, = am.plot([], [], "o", color=c["ink"], ms=8, mec=c["bg"], mew=1.5)
        ar = fig.add_axes([0.07, 0.215, 0.91, 0.145]); MF.style(ar, c, grid=None); plt.setp(ar.get_xticklabels(), visible=False)
        ar.imshow(R, aspect="auto", extent=(t[0], t[-1] + 0.25, len(tau), 0), vmin=-2, vmax=2, cmap=LinearSegmentedColormap.from_list("d", [c["blue"], c["bg"], c["orange"]]), interpolation="nearest")
        ar.set_yticks([4, len(tau) - 4]); ar.set_yticklabels([f"{tau[0]:.2f} s", f"{tau[-1]:.0f} s"]); ar.set_title(f"The {len(tau)} leaky timers of S_t, by time constant: the fastest at the top, the slowest at the bottom", loc="left", color=c["ink"], fontsize=9)
        aa = fig.add_axes([0.07, 0.085, 0.91, 0.085], sharex=ar); MF.style(aa, c, grid=None); aa.plot(t + 0.125, p9[me], color=MF.CRITICAL, lw=1.6); aa.plot(t + 0.125, p2[me], color=MF.GOOD, lw=1.6)
        aa.axhline(GO_VETO, color=MF.CRITICAL, lw=0.8, ls=(0, (2, 3))); aa.axhline(START_P, color=MF.GOOD, lw=0.8, ls=(0, (2, 3))); aa.set_ylim(0, 1); aa.set_yticks([0, 1]); aa.set_xlabel("route time, s", color=c["ink2"], fontsize=9)
        aa.set_title("Read from that state:  P(a start now meets a road user within 4 s), hold above 0.30    P(launch within 1 s), start above 0.60", loc="left", color=c["ink"], fontsize=9)
        cur = [a.axvline(t[0], color=c["ink"], lw=1.2) for a in (ar, aa)]; frames = []
        for i, j in enumerate(me):
            if Z["v"][j] < 0.3 and Z["step"][j] % 10: continue          # every second look while the car stands
            held = MG.small(f"{drive}raw/{Z['step'][j]:05d}.jpg", held); shot.set_data(held.astype(np.uint8)); x, y, w, h = cell_of(int(win[i]), 430, 150); box.set_bounds(x, y, w, h)
            clock.set_text(f"t = {t[i]:5.1f} s     " + ("standing" if Z["v"][j] < 0.3 else f"driving {Z['v'][j]:.1f} m/s")); chip.set_facecolor(tint[kind[j]]); say.set_text(words[kind[j]] % (p9[j], p2[j])[kind[j]] if kind[j] < 2 else words[2])
            a = max(0, i - 80); trail.set_data(Y[me[a:i + 1], 0], Y[me[a:i + 1], 1]); dot.set_data([Y[j, 0]], [Y[j, 1]])
            for l in cur: l.set_xdata([t[i] + 0.125] * 2)
            fig.canvas.draw(); frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig); MG.save_gif(frames, out.replace(".gif", f"_{mode}.gif"), 90)


if __name__ == "__main__":
    assert cell_of(0, 12, 4) == (0, 0, 1, 1) and cell_of(31, 12, 4) == (7, 3, 1, 1) and cell_of(61, 12, 4) == (3, 3, 3, 1)      # left tile's first cell, centre tile's last, the whole-frame grid
    if len(sys.argv) > 2 and sys.argv[1] == "cache": cache(sys.argv[2], sys.argv[3], sys.argv[4:])
    elif len(sys.argv) > 2 and sys.argv[1] == "gif": gif(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6]), sys.argv[7])
    else: print(__doc__)
