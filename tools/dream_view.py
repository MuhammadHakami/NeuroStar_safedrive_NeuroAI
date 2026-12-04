"""README clip of the frozen world model (the released V-JEPA 2 encoder and predictor that SafeDrive-VLA dreams with): at a stand of a
recorded drive, its dream of the scene 1 s ahead under "the car stays" against the scene that came. Analysis only: nothing is trained,
nothing here is read at driving time.

    python tools/dream_view.py cache <run dir> <route> <first step> <last step> <cache.npz>      # GPU, from the repository root
    python tools/dream_view.py gif <cache.npz> <run dir> <out.gif> [looks played = 140]          # CPU -> <out>_light.gif, <out>_dark.gif

cache, per look (every 0.5 s): for each of the 256 latent tokens, how far the dream at +1 s is from the present (the change the model
expects) and how far the real scene at +1 s is (the change that came), as 1 - cosine; and for +0.5 ... +2.5 s the mean cosine of the
dream with the real scene, beside that of the present frame with it ("nothing changes").
The run must hold the front frames (SAFEDRIVE_SAVE_RAW=1 or 2)."""
import glob, os, sys
import numpy as np

AHEAD = 1          # index of the dreamed step that is drawn: 0.5 s per step, so +1.0 s


def cache(run, route, first, last, out):
    import cv2, torch
    sys.path.insert(0, ".")
    from safedrive_vla.models.dreaming import WorldModelDreamer
    torch.cuda.set_per_process_memory_fraction(0.10); dr = WorldModelDreamer("ckpts/vjepa2/vitl.pt", "ckpts/safedrive-vla/world_model/latest.pt").cuda().eval()
    d = sorted(glob.glob(f"{run}/b2d_c/viz/bench2drive_{route}_*/*/"))[-1]; ln = lambda x: torch.nn.functional.layer_norm(x.float(), (x.size(-1),)); cos = torch.nn.functional.cosine_similarity
    fr = lambda s: cv2.resize(cv2.cvtColor(cv2.imread(f"{d}raw/{s:05d}.jpg"), cv2.COLOR_BGR2RGB), (256, 256), interpolation=cv2.INTER_LINEAR)          # as agent_safedrive._world_model_inputs
    tube = lambda S: torch.from_numpy(np.stack([np.stack([fr(s - 5), fr(s)]).transpose(0, 3, 1, 2) for s in S])).cuda()                                  # the last two frames at 4 Hz
    enc = lambda S: ln(dr.world_model.encode((tube(S).float() / 255).permute(0, 2, 1, 3, 4).contiguous()))
    steps = [s for s in range(first, last + 1, 10) if os.path.exists(f"{d}raw/{s + 50:05d}.jpg")]; R = dict(dream=[], real=[], cos_dream=[], cos_now=[])
    with torch.no_grad():
        for k in range(0, len(steps), 16):
            S = steps[k:k + 16]; z0 = enc(S); stay = ln(dr(tube(S), torch.zeros(len(S), dr.rollout_steps, 3).cuda(), torch.zeros(len(S), 4).cuda()))      # the car stands: no motion, zero ego state
            zt = torch.stack([enc([s + 10 * j for s in S]) for j in range(1, dr.rollout_steps + 1)], 1)                                                    # the scenes that came, +0.5 ... +2.5 s
            R["dream"].append(1 - cos(z0, stay[:, AHEAD], -1)); R["real"].append(1 - cos(z0, zt[:, AHEAD], -1))
            R["cos_dream"].append(cos(stay, zt, -1).mean(-1)); R["cos_now"].append(cos(z0[:, None], zt, -1).mean(-1))
    R = {k: torch.cat(v).cpu().numpy() for k, v in R.items()}; np.savez_compressed(out, steps=np.array(steps), route=route, **R)
    for j in range(R["cos_dream"].shape[1]):
        print(f"+{0.5 * (j + 1):.1f} s: cosine with the real scene, dream {R['cos_dream'][:, j].mean():.3f}, present frame {R['cos_now'][:, j].mean():.3f}; the dream is closer on {100 * (R['cos_dream'][:, j] > R['cos_now'][:, j]).mean():.0f} % of {len(steps)} looks")
    print(f"of the 26 tokens the dream changes most, {np.mean([len(set(a.argsort()[-26:]) & set(b.argsort()[-26:])) for a, b in zip(R['dream'], R['real'])]):.1f} are among the 26 that changed most (chance 2.6)")


def gif(path, run, out, shown=140):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import make_figures as MF, make_gifs as MG
    Z = np.load(path); steps = Z["steps"]; t = steps / 20; a, b = Z["cos_dream"][:, AHEAD], Z["cos_now"][:, AHEAD]; d = sorted(glob.glob(f"{run}/b2d_c/viz/bench2drive_{Z['route']}_*/*/"))[-1]
    def lit(im, change, colour):          # the 16 x 16 token grid over the frame: the more a token changes, the more of the colour
        w = np.kron(np.clip((change.reshape(16, 16) - 0.25) / 0.5, 0, 1) * 0.8, np.ones((im.shape[0] // 16 + 1, im.shape[1] // 16 + 1)))[: im.shape[0], : im.shape[1], None]
        return (im * (1 - w) + np.array(colour) * w).astype(np.uint8)
    for mode, c in MF.MODES.items():
        tint = [int(c["orange"][i:i + 2], 16) for i in (1, 3, 5)]; fig = plt.figure(figsize=(10, 4.5), dpi=100); fig.patch.set_facecolor(c["bg"])
        fig.text(0.02, 0.925, "The frozen world model at the same stand: its dream of the next second, and what came", color=c["ink"], fontsize=12.5, fontweight="bold")
        ax = [fig.add_axes([x0, 0.37, 0.42, 210 / 450]) for x0 in (0.02, 0.51)]; shots, held = [], [None, None]
        for k, (x, words) in enumerate(zip(ax, ("Now. Orange: where the dream expects change within 1 s", "1 s later. Orange: where the scene did change"))):
            x.axis("off"); shots.append(x.imshow(np.zeros((210, 420, 3), np.uint8), interpolation="nearest")); fig.text(0.02 + 0.49 * k, 0.855, words, color=c["ink"], fontsize=9.5)
        clock = fig.text(0.98, 0.925, "", color=c["ink2"], fontsize=10, ha="right")
        ac = fig.add_axes([0.07, 0.11, 0.76, 0.15]); MF.style(ac, c, grid="y"); ac.plot(t, a, color=c["blue"], lw=1.8); ac.plot(t, b, color=c["mute"], lw=1.8); ac.set_xlim(t[0], t[-1]); ac.set_xlabel("route time, s", color=c["ink2"], fontsize=9)
        ac.set_title(f"Likeness to the real scene 1 s later (cosine of the latents): the dream is closer than the present frame on {100 * (a > b).mean():.0f} % of {len(a)} looks", loc="left", color=c["ink"], fontsize=9)
        fig.text(0.84, 0.215, f"the dream  {a.mean():.2f}", color=c["blue"], fontsize=9, fontweight="bold"); fig.text(0.84, 0.145, f"the present frame  {b.mean():.2f}", color=c["ink2"], fontsize=9, va="center")
        cur = ac.axvline(t[0], color=c["ink"], lw=1.2); frames = []
        for i, s in enumerate(steps[: int(shown)]):          # the curve is the whole stand; the clip plays its first `shown` looks
            for k, (step, change) in enumerate(((s, Z["dream"][i]), (s + 20, Z["real"][i]))):
                held[k] = MG.small(f"{d}raw/{step:05d}.jpg", held[k], (420, 210), 1.0); shots[k].set_data(lit(held[k], change, tint))
            cur.set_xdata([t[i]] * 2); clock.set_text(f"t = {t[i]:5.1f} s"); fig.canvas.draw(); frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig); MG.save_gif(frames, out.replace(".gif", f"_{mode}.gif"), 120, 64)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "cache": cache(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6])
    elif len(sys.argv) > 2 and sys.argv[1] == "gif": gif(*sys.argv[2:6])
    else: print(__doc__)
