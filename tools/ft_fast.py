"""Fast adapter experiments: the frozen vision encoder and world model run once, only the language model is trained.

    python tools/ft_fast.py cache                                       # once (about 15 min)
    python tools/ft_fast.py run --rank 2 --layers 0 23 --steps 400 ...  # minutes; test on held-out routes
Held-out routes as in finetune_speed_dropout.py. Adapters are compared on the same cached frames as the released model (rank 0).
"""
from __future__ import annotations

import argparse, hashlib, json, os, random, sys, time, types
import numpy as np
import torch

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.abspath(__file__)) + "/probes", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import finetune_speed_dropout as F  # noqa: E402

OUT, TILES = f"{F.ROOT}/database/ft_cache", 4
N = {"train": dict(go=2300, wait=2500, moving=2500), "test": dict(go=400, wait=400, moving=300)}
CLASS = {"go": lambda r: r[2] < F.STILL and r[3] > 1.0, "wait": lambda r: r[2] < F.STILL and r[3] < F.STILL, "moving": lambda r: r[2] > 2.0}


class Frames(torch.utils.data.Dataset):
    def __init__(self, ds, rows, col): self.ds, self.rows, self.col = ds, rows, col
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        random.seed(i)
        try:
            s = self.ds[self.rows[i][0]]
        except (OSError, KeyError, IndexError, ValueError):
            return None
        return self.col([s]), self.col([F.with_prompt(s, True)])


def cache(a):
    model, proc, cfg = F.load()
    ds, wm = F.dataset(cfg); idx = F.index(ds); rng = random.Random(0); rows, meta = [], []
    for split, sizes in N.items():
        for name, n in sizes.items():
            pool = [r for r in idx if F.held_out(r[1]) == (split == "test") and CLASS[name](r)]
            for r in rng.sample(pool, min(n, len(pool))):
                rows.append(r); meta.append(dict(split=split, cls=name, route=r[1], v=r[2], v1=r[3]))
    order = list(range(len(rows))); rng.shuffle(order); rows, meta = [rows[i] for i in order], [meta[i] for i in order]   # an interrupted cache stays balanced
    os.makedirs(OUT, exist_ok=True); hidden = model.vlm.get_input_embeddings().weight.shape[1]
    feat = np.lib.format.open_memmap(f"{OUT}/feat.npy", "w+", np.float16, (len(rows), TILES, 256, hidden))
    col = F.collator(proc, model, cfg, wm); dl = torch.utils.data.DataLoader(Frames(ds, rows, col), batch_size=None, num_workers=a.workers, prefetch_factor=4)
    keep, t0 = [], time.time(); core = model.vlm.base_model.model.model
    for i, x in enumerate(dl):
        if x is None or x[0].pixel_values.shape[0] != TILES:
            continue
        b, h = x
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            feat[i] = core.get_image_features(b.pixel_values.cuda().to(torch.bfloat16), return_dict=True).pooler_output.float().cpu().numpy().astype(np.float16)
            model.set_conditioning(b.target_points.cuda(), b.wm_tubelet.cuda(), b.wm_actions.cuda(), b.wm_state.cuda()); w = model._world_tokens[0].float().cpu()
        keep.append(dict(meta[i], i=i, world=w, target=b.target_points[0], path=b.path[0], ids=[b.input_ids[0], h.input_ids[0]], labels=[b.labels[0], h.labels[0]]))
        if len(keep) % 500 == 0:
            torch.save(keep, f"{OUT}/meta.pt"); print(len(keep), "of", len(rows), f"{time.time()-t0:.0f} s", flush=True)
    feat.flush(); torch.save(keep, f"{OUT}/meta.pt"); print("CACHED", len(keep), f"{time.time()-t0:.0f} s", flush=True)


class Fast:
    """The policy with cached image features and world tokens."""

    def __init__(self, a):
        self.model, self.proc, self.cfg = F.load(None, a.rank, a.layers)
        self.meta, self.feat = torch.load(f"{OUT}/meta.pt", weights_only=False), np.load(f"{OUT}/feat.npy", mmap_mode="r")
        self.core, self.pad, self.now = self.model.vlm.base_model.model.model, self.proc.tokenizer.pad_token_id, None
        self.core.get_image_features = lambda *x, **k: types.SimpleNamespace(pooler_output=self.now)

    def causes(self, final=False, bs=24):
        """Held-out standing frames by true cause and camera shift: plan of 10 actions (go within 1 s / 2.5 s), mode token, impossible first actions."""
        import stage_trace as S; from team_code.feasible import allowed; from safedrive_vla.action_tokenizer import ActionTokenizer
        tok = ActionTokenizer.from_file(self.cfg.model.action_token.codebook_path); T = self.proc.tokenizer; modes = [T.convert_tokens_to_ids(x) for x in ("<FALLBACK>", "<CAUTIOUS>", "<STRICT>")]
        lab = torch.load(f"{OUT}/labels.pt", weights_only=False); half = lambda r: (int(hashlib.md5(("half" + os.path.basename(r["route"])).encode()).hexdigest(), 16) % 2 == 0) == final
        R = [(r, S.group(lab[r["i"]])) for r in self.meta if r["split"] == "test" and r["i"] in lab and half(r)]; R = [(r, g) for r, g in R if g and g != "go_unknowable"]
        A, ok0 = [], allowed(tok.codebook, 0.0); self.model.eval()
        for k in range(0, len(R), bs):
            rows = [r for r, _ in R[k:k + bs]]; inp, att, _ = self.batch(rows, [0] * len(rows), True)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                g = self.model.vlm.generate(input_ids=inp, attention_mask=att, pixel_values=self.now, do_sample=False, max_new_tokens=12, pad_token_id=self.pad, output_logits=True, return_dict_in_generate=True)
            l = g.logits[0][:, modes].float(); m = torch.logsumexp(l[:, 1:], 1) - l[:, 0]
            for q, row in enumerate(g.sequences[:, inp.shape[1]:].tolist()):
                ii = [t - self.model.action_start_id for t in row if self.model.action_start_id <= t < self.model.action_end_id][:10]; xy = tok.rollout_xy(ii + [1089] * (10 - len(ii)))
                A.append((np.linalg.norm(xy[1] - xy[3]) * 2, np.hypot(*tok.codebook[ii + [1089]][:, :2].T).max() * 4, float(m[q]), not ok0[ii[0]] if ii else True))
        A, g = np.array(A, float), np.array([g for _, g in R]); sh = []
        for r, _ in R: random.seed(r["i"]); sh.append(random.random() <= 0.5)
        sh, go, rt = np.array(sh), np.char.startswith(g.astype(str), "go"), np.array([r["route"] for r, _ in R]); res = {}
        for name, i in (("clean", ~sh), ("shifted", sh)):
            y = go[i].astype(int); f = lambda c: round(F.auc(A[i][:, c], y), 3)
            res[name] = dict(n=[int(y.sum()), int((1 - y).sum())], auc_1s=f(0), ci=S.boot(rt[i], lambda k: F.auc(A[i][k, 0], y[k])), auc_2s5=f(1), auc_mode=f(2), go1s_when_expert_goes=round(float((A[i][y == 1, 0] > 1).mean()), 2), go1s_when_waits=round(float((A[i][y == 0, 0] > 1).mean()), 2), impossible=round(float(A[i][:, 3].mean()), 3))
        mv = [r for r in self.meta if r["split"] == "test" and r["cls"] == "moving" and half(r)]; m = self.plans(mv, 0); res["moving_error"] = round(float(np.abs(m - np.array([r["v1"] for r in mv])).mean()), 3)
        return res

    def batch(self, rows, hide, prompt_only=False):
        ids = [r["ids"][h] for r, h in zip(rows, hide)]; lab = [r["labels"][h] for r, h in zip(rows, hide)]
        if prompt_only:
            ids = [x[: int((y != -100).nonzero()[0])] for x, y in zip(ids, lab)]
        L = max(map(len, ids)); pad = lambda xs, v: torch.stack([torch.cat([torch.full((L - len(x),), v, dtype=x.dtype), x]) for x in xs]).cuda()
        self.now = torch.from_numpy(np.stack([self.feat[r["i"]] for r in rows])).flatten(0, 1).cuda().to(torch.bfloat16)
        self.model._target_points = torch.stack([r["target"] for r in rows]).cuda(); self.model._world_tokens = torch.stack([r["world"] for r in rows]).cuda()
        inp = pad(ids, self.pad); return inp, (inp != self.pad).long(), None if prompt_only else pad(lab, -100)

    def loss(self, rows, hide):
        inp, att, lab = self.batch(rows, hide)
        n = int((lab != -100).any(0).float().flip(0).cumsum(0).gt(0).sum()); n = lab.shape[1] - int((lab != -100).any(0).nonzero()[0]) + 1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.model.vlm(input_ids=inp, attention_mask=att, pixel_values=self.now, logits_to_keep=n)
        lo, y = out.logits[:, :-1].float(), lab[:, -n + 1:]
        return torch.nn.functional.cross_entropy(lo.reshape(-1, lo.shape[-1]), y.reshape(-1), ignore_index=-100)

    @torch.inference_mode()
    def plans(self, rows, hide, bs=24):
        from safedrive_vla.action_tokenizer import ActionTokenizer
        tok = ActionTokenizer.from_file(self.cfg.model.action_token.codebook_path); out = []
        for k in range(0, len(rows), bs):
            S = rows[k:k + bs]; inp, att, _ = self.batch(S, [hide] * len(S), True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                g = self.model.vlm.generate(input_ids=inp, attention_mask=att, pixel_values=self.now, do_sample=False, max_new_tokens=6, pad_token_id=self.pad)
            for row in g[:, inp.shape[1]:].tolist():
                ii = [t - self.model.action_start_id for t in row if self.model.action_start_id <= t < self.model.action_end_id][:10]
                xy = tok.rollout_xy(ii + [0] * (10 - len(ii))); out.append(float(np.linalg.norm(xy[1] - xy[3]) * 2.0))
        return np.array(out)

    def test(self, final=False):
        """Validation routes (configurations are chosen on these) or, with final, the test routes (looked at once, for the winner)."""
        half = lambda r: (int(hashlib.md5(("half" + os.path.basename(r["route"])).encode()).hexdigest(), 16) % 2 == 0) == final
        self.model.eval(); T = {c: [r for r in self.meta if r["split"] == "test" and r["cls"] == c and half(r)] for c in CLASS}; res = {"part": "TEST" if final else "val"}
        for hide, name in ((0, "speed shown"), (1, "unknown")):
            g, w = self.plans(T["go"], hide), self.plans(T["wait"], hide); y = np.r_[np.ones(len(g)), np.zeros(len(w))]; s = np.r_[g, w]
            # interval over routes, not frames: frames of one route are not independent
            routes = np.array([r["route"] for r in T["go"]] + [r["route"] for r in T["wait"]]); u = np.unique(routes); rng = np.random.default_rng(0); bo = []
            for _ in range(300):
                j = np.concatenate([np.where(routes == q)[0] for q in rng.choice(u, len(u))]); bo.append(F.auc(s[j], y[j]))
            res[name] = dict(auc=round(F.auc(s, y), 3), ci90=[round(float(np.nanpercentile(bo, q)), 3) for q in (5, 95)], go_expert_goes=round(float((g > 1).mean()), 3), go_expert_waits=round(float((w > 1).mean()), 3))
        m = self.plans(T["moving"], 0); res["moving_error"] = round(float(np.abs(m - np.array([r["v1"] for r in T["moving"]])).mean()), 3)
        res["n"] = {c: len(v) for c, v in T.items()}; res["routes"] = len(u)
        return res

    def train(self, a):
        P = [p for p in self.model.parameters() if p.requires_grad]; opt = torch.optim.AdamW(P, lr=a.lr, weight_decay=0.0); rng = random.Random(a.seed)
        if a.fixed:
            fx = torch.load(f"{OUT}/fixed.pt", weights_only=False); self.meta = [dict(r, ids=fx[r["i"]][0], labels=fx[r["i"]][1]) if r["i"] in fx else r for r in self.meta]
        tr = {c: [r for r in self.meta if r["split"] == "train" and r["cls"] == c] for c in CLASS}; t0, run = time.time(), []
        print(f"adapter {sum(p.numel() for p in P)/1e3:.0f} k weights = {sum(p.numel() for p in P)*3/8e3:.0f} KB at 3 bits; frames {[len(v) for v in tr.values()]}", flush=True)
        for step in range(1, a.steps + 1):
            for g in opt.param_groups:
                g["lr"] = a.lr * min(1.0, step / 20) * 0.5 * (1 + np.cos(np.pi * step / a.steps))
            c = rng.choices(list(CLASS), (0.3, 0.3, 0.4), k=a.batch); rows = [rng.choice(tr[k]) for k in c]
            loss = self.loss(rows, [int(k != "moving" and rng.random() < a.hide) for k in c]); loss.backward()
            torch.nn.utils.clip_grad_norm_(P, 0.3); opt.step(); opt.zero_grad(set_to_none=True); run.append(float(loss.detach()))
            if step % 50 == 0:
                print(f"step {step} loss {np.mean(run[-50:]):.3f} {time.time()-t0:.0f} s", flush=True)
            if step % a.every == 0 or step == a.steps:
                print("TEST", step, json.dumps(self.causes(a.final) if a.fixed else self.test(a.final)), flush=True); self.model.train()
        if a.out:
            torch.save({n: p.detach().cpu() for n, p in self.model.named_parameters() if p.requires_grad}, a.out)


def main():
    p = argparse.ArgumentParser(); p.add_argument("mode", choices=("cache", "run")); p.add_argument("--rank", type=int, default=0); p.add_argument("--layers", type=int, nargs=2, default=(0, 23))
    p.add_argument("--steps", type=int, default=0); p.add_argument("--batch", type=int, default=8); p.add_argument("--lr", type=float, default=3e-4); p.add_argument("--hide", type=float, default=0.5)
    p.add_argument("--every", type=int, default=200); p.add_argument("--seed", type=int, default=0); p.add_argument("--workers", type=int, default=6); p.add_argument("--out"); p.add_argument("--fixed", action="store_true"); p.add_argument("--final", action="store_true"); a = p.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.3)
    if a.mode == "cache":
        return cache(a)
    f = Fast(a); print("CONFIG", vars(a), flush=True)
    if a.steps == 0 or a.rank:
        print("TEST 0", json.dumps(f.causes(a.final) if a.fixed else f.test(a.final)), flush=True)      # the released model (a new adapter starts at zero)
    if a.steps:
        f.train(a)


if __name__ == "__main__":
    main()
