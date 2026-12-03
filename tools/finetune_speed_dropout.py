"""LoRA fine-tune of the released policy against the speed shortcut: the plan follows the speed written in the prompt.

    python tools/finetune_speed_dropout.py index                     # CPU: index the unpacked data, print the counts
    python tools/finetune_speed_dropout.py eval  [--ckpt lora.pt]    # go / wait separation on held-out routes
    python tools/finetune_speed_dropout.py train --out lora.pt --steps 3000

Training frames of low speed show "Current speed: unknown." half of the time, so the decision has to come from the image.
Only the LoRA weights are trained. Routes are split by directory: 15 % are never trained on here (the released model has
seen them, which favours the baseline in the comparison). Success, fixed beforehand: on held-out standing frames the AUC
"expert starts within 1 s" of the planned speed with the unknown prompt beats the released model with its own prompt, with
the moving-frame speed error no more than 5 % worse.
"""
from __future__ import annotations

import argparse, glob, gzip, json, math, os, random, re, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from safedrive_vla.data.datamodule import LMDRIVE_TEMPLATES, SafeDriveDataModule  # noqa: E402
from safedrive_vla.data.dataset import DrivingDataset  # noqa: E402

DATA, CACHE, STILL = f"{ROOT}/database/simlingo", f"{ROOT}/database/index.json", 0.3
UNKNOWN = "Current speed: unknown."


def mask(prompt: str) -> str:
    return re.sub(r"^Current speed: [\d.]+ m/s\.", UNKNOWN, prompt)


def build_index(ds) -> list:
    """(dataset index, route, speed now, speed 1 s later) of every sample."""
    out, cache = [], {}
    for i in range(len(ds)):
        d, s = str(ds.measurements[i], "utf-8"), int(ds.sample_start[i])
        if d not in cache:
            cache = {d: [json.load(gzip.open(f, "rt"))["speed"] for f in sorted(glob.glob(f"{d}/*.json.gz"))]}
        v = cache[d]
        if s + 4 < len(v):
            out.append((i, os.path.dirname(d), float(v[s]), float(v[s + 4])))
    return out


def index(ds, rebuild=False) -> list:
    key = [str(m, "utf-8") for m in ds.measurements]          # positions move when another archive is unpacked: cache by path
    old = {tuple(r[0]): r[1:] for r in json.load(open(CACHE))} if os.path.exists(CACHE) and not rebuild else {}
    if len(old) < 0.95 * len(ds):
        fresh = build_index(ds); json.dump([[(key[i], int(ds.sample_start[i])), *r] for i, *r in fresh], open(CACHE, "w"))
        return fresh
    return [(i, *old[(key[i], int(ds.sample_start[i]))]) for i in range(len(ds)) if (key[i], int(ds.sample_start[i])) in old]


def held_out(route: str) -> bool:
    import hashlib
    return int(hashlib.md5(os.path.relpath(route, DATA).encode()).hexdigest(), 16) % 100 < 15


def auc(score, y):
    p, n = score[y == 1], score[y == 0]
    return float(np.mean((p[:, None] > n[None]) + 0.5 * (p[:, None] == n[None]))) if len(p) and len(n) else float("nan")


def dataset(cfg):
    wm = dict(cfg.model.world_model)
    return DrivingDataset(split="train", bucket_name="all", data_root=DATA, data_scale=1.0, lmdrive_templates=LMDRIVE_TEMPLATES,
                          codebook_path=cfg.model.action_token.codebook_path, use_mode_token=True, world_model=wm), wm


def load(ckpt=None, rank=0, layers=(0, 23)):
    """rank 0: train the released rank-32 LoRA itself. rank > 0: freeze it and train a new adapter of that rank next to it."""
    from team_code.agent_safedrive import load_policy
    model, proc, cfg = load_policy(f"{ROOT}/ckpts/safedrive-vla/safedrive_vla/model.ckpt", torch.device("cuda"))
    if rank:
        from peft import LoraConfig
        pick = "|".join(str(i) for i in range(layers[0], layers[1] + 1))
        model.vlm.add_adapter("speed", LoraConfig(r=rank, lora_alpha=rank * 2, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                              target_modules=rf".*language_model\.layers\.({pick})\.(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)"))
        model.vlm.base_model.set_adapter(["default", "speed"])
        model.cuda()
    for n, p in model.named_parameters():
        p.requires_grad = ("lora_" in n and ".speed." in n) if rank else "lora_" in n
        if p.requires_grad:
            p.data = p.data.float()
    if ckpt:
        missing = model.load_state_dict(torch.load(ckpt, map_location="cuda"), strict=False).unexpected_keys
        assert not missing, missing[:3]
    return model, proc, cfg


def collator(proc, model, cfg, wm):
    return SafeDriveDataModule(proc, DATA, 1.0, cfg.model.action_token.codebook_path, model.action_start_id, 2048, 1, 0, {}, {}, True, wm).collate


def with_prompt(sample, hide: bool):
    if not hide:
        return sample
    conv = json.loads(json.dumps(sample.conversation))
    conv[0]["content"][0]["text"] = mask(conv[0]["content"][0]["text"])
    assert UNKNOWN in conv[0]["content"][0]["text"], conv[0]["content"][0]["text"][:80]
    return sample._replace(conversation=conv, wm_state=np.zeros_like(sample.wm_state))


@torch.inference_mode()
def evaluate(model, proc, cfg, ds, wm, idx, n=400, seed=0):
    from safedrive_vla.action_tokenizer import ActionTokenizer
    from safedrive_vla.constants import world_block_text
    from PIL import Image
    tok, rng = ActionTokenizer.from_file(cfg.model.action_token.codebook_path), random.Random(seed)
    ho = [r for r in idx if held_out(r[1])]
    still, moving = [r for r in ho if r[2] < STILL], [r for r in ho if r[2] > 2]
    go, wait = [r for r in still if r[3] > 1.0], [r for r in still if r[3] < STILL]
    pick = [rng.sample(x, min(n, len(x))) for x in (go, wait, moving)]
    res = {}
    for hide in (False, True):
        plans = []
        for group in pick:
            p = []
            for k in range(0, len(group), 8):
                random.seed(k)
                S = [with_prompt(ds[r[0]], hide) for r in group[k:k + 8]]
                text = proc.apply_chat_template([[{"role": "user", "content": [{"type": "text", "text": s.conversation[0]["content"][0]["text"] + world_block_text(int(wm["rollout_steps"]))}, {"type": "image"}]}] for s in S],
                                                add_generation_prompt=True, tokenize=False)
                inp = proc(text=text, images=[Image.fromarray(np.transpose(s.image[0], (1, 2, 0))) for s in S], padding=True, return_tensors="pt").to("cuda")
                model.set_conditioning(torch.tensor(np.stack([s.target_points for s in S]), dtype=torch.float32).cuda(), torch.from_numpy(np.stack([s.wm_tubelet for s in S])).cuda(),
                                       torch.from_numpy(np.stack([s.wm_actions for s in S]).astype(np.float32)).cuda(), torch.from_numpy(np.stack([s.wm_state for s in S]).astype(np.float32)).cuda())
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    g = model.vlm.generate(**inp, do_sample=False, max_new_tokens=6, pad_token_id=proc.tokenizer.pad_token_id or proc.tokenizer.eos_token_id)
                model.clear_conditioning()
                for row in g[:, inp["input_ids"].shape[1]:].tolist():
                    ii = [t - model.action_start_id for t in row if model.action_start_id <= t < model.action_end_id][:10]
                    xy = tok.rollout_xy(ii + [0] * (10 - len(ii)))
                    p.append(float(np.linalg.norm(xy[1] - xy[3]) * 2.0))
            plans.append(np.array(p))
        g, w, m = plans
        score, y = np.r_[g, w], np.r_[np.ones(len(g)), np.zeros(len(w))]
        res["unknown" if hide else "true speed"] = dict(auc=auc(score, y), go_when_expert_goes=float((g > 1).mean()), go_when_expert_waits=float((w > 1).mean()),
                                                        moving_error=float(np.mean(np.abs(m - np.array([r[3] for r in pick[2]])))), n=[len(x) for x in plans])
    return res


@torch.inference_mode()
def bits(model, proc, cfg, ds, wm, idx, n=240):
    """Code length of the expert's answer under the released model, per frame class (engram.com/blog/lora-size: rank from dataset bits)."""
    col, rng, tr = collator(proc, model, cfg, wm), random.Random(0), [r for r in idx if not held_out(r[1])]
    groups = {"go": [r for r in tr if r[2] < STILL and r[3] > 1.0], "wait": [r for r in tr if r[2] < STILL and r[3] < STILL], "moving": [r for r in tr if r[2] >= STILL]}
    total = {True: 0.0, False: 0.0}
    for name, g in groups.items():
        for hide in (False, True):
            b = []
            for k in range(0, min(n, len(g)), 2):
                S = [with_prompt(ds[r[0]], hide) for r in rng.sample(g, 2)]
                x = col(S); x = type(x)(*[t.cuda() if torch.is_tensor(t) else t for t in x])
                model.set_conditioning(x.target_points, x.wm_tubelet, x.wm_actions, x.wm_state)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits, _ = model.forward_vlm(x.input_ids, x.attention_mask, x.pixel_values)
                model.clear_conditioning()
                lab = x.labels[:, 1:]; m = lab != -100
                ce = torch.nn.functional.cross_entropy(logits[:, :-1][m].float(), lab[m], reduction="sum")
                b.append(float(ce) / math.log(2) / 2)
            total[hide] += np.mean(b) * len(g)
            print(f"{name:7s} {'unknown' if hide else 'true speed':10s}: {np.mean(b):6.1f} bits per frame, {len(g)} frames, {np.mean(b)*len(g)/8e3:8.0f} KB", flush=True)
    n_lora = sum(p.numel() for k, p in model.named_parameters() if "lora_" in k); per_rank = n_lora / 32
    print(f"dataset {total[False]/8e3:.0f} KB (true speed) / {total[True]/8e3:.0f} KB (unknown); released LoRA {n_lora/1e6:.1f} M weights = {n_lora*3.0/8e6:.1f} MB at 3 bits per weight; per rank {per_rank/1e3:.0f} k weights = {per_rank*3/8e3:.0f} KB")
    print(f"rank that could memorise all answers: {total[True]/(per_rank*3):.2f}   (1.5 bits per weight: {total[True]/(per_rank*1.5):.2f})")


def train(model, proc, cfg, ds, wm, idx, a):
    tr = [r for r in idx if not held_out(r[1])]
    groups = [[r for r in tr if r[2] < STILL and r[3] > 1.0], [r for r in tr if r[2] < STILL and r[3] < STILL], [r for r in tr if r[2] >= STILL]]
    assert all(groups), [len(g) for g in groups]
    col = collator(proc, model, cfg, wm)

    class Mix(torch.utils.data.IterableDataset):
        def __iter__(self):
            w = torch.utils.data.get_worker_info(); rng = random.Random(1000 + (w.id if w else 0)); random.seed(rng.random())
            while True:
                S = []
                while len(S) < a.batch:
                    g = rng.choices(range(3), (0.3, 0.3, 0.4))[0]
                    r = rng.choice(groups[g])
                    try:
                        S.append(with_prompt(ds[r[0]], rng.random() < (0.5 if g < 2 else 0.2)))
                    except (OSError, KeyError, IndexError):
                        continue
                yield col(S)
    dl = iter(torch.utils.data.DataLoader(Mix(), batch_size=None, num_workers=a.workers, pin_memory=True))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    print(f"training {sum(p.numel() for p in params)/1e6:.1f} M LoRA weights; frames go/wait/moving {[len(g) for g in groups]}", flush=True)
    model.train(); t0, run = time.time(), []
    for step in range(1, a.steps + 1):
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1.0, step / 100) * max(0.0, 1 - step / a.steps)
        for _ in range(a.accum):
            b = next(dl); b = type(b)(*[x.cuda(non_blocking=True) if torch.is_tensor(x) else x for x in b])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model.compute_losses(b)
            (loss["loss"] / a.accum).backward()
        torch.nn.utils.clip_grad_norm_(params, 0.3); opt.step(); opt.zero_grad(set_to_none=True)
        run.append(float(loss["action_loss"]))
        if step % 100 == 0:
            print(f"step {step} action loss {np.mean(run[-100:]):.3f} {time.time()-t0:.0f} s", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            torch.save({n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}, a.out)
            model.eval(); print("eval", step, json.dumps(evaluate(model, proc, cfg, ds, wm, idx, 200)), flush=True); model.train()


def main():
    p = argparse.ArgumentParser(); p.add_argument("mode", choices=("index", "eval", "train", "bits")); p.add_argument("--ckpt"); p.add_argument("--out", default=f"{ROOT}/work_dirs/lora_speed.pt")
    p.add_argument("--steps", type=int, default=3000); p.add_argument("--batch", type=int, default=2); p.add_argument("--accum", type=int, default=4); p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--rank", type=int, default=0); p.add_argument("--n", type=int, default=200); p.add_argument("--layers", type=int, nargs=2, default=(0, 23)); p.add_argument("--workers", type=int, default=4); p.add_argument("--eval-every", type=int, default=500); a = p.parse_args()
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(f"{ROOT}/ckpts/safedrive-vla/safedrive_vla/config.yaml")
    ds, wm = dataset(cfg)
    idx = index(ds, a.mode == "index")
    if a.mode == "index" or len(idx) == 0:
        st = [r for r in idx if r[2] < STILL]
        print(f"{len(idx)} frames, {len({r[1] for r in idx})} routes, held out {len({r[1] for r in idx if held_out(r[1])})}; standing {len(st)}: expert goes {sum(r[3] > 1 for r in st)}, waits {sum(r[3] < STILL for r in st)}")
        return
    torch.cuda.set_per_process_memory_fraction(0.28)     # the simulators share this GPU
    model, proc, cfg = load(a.ckpt, a.rank, a.layers)
    if a.mode == "bits":
        bits(model, proc, cfg, ds, wm, idx)
    elif a.mode == "eval":
        print(json.dumps(evaluate(model, proc, cfg, ds, wm, idx, a.n)))
    else:
        train(model, proc, cfg, ds, wm, idx, a)


if __name__ == "__main__":
    assert mask("Current speed: 0.0 m/s. Command: x.") == UNKNOWN + " Command: x." and mask("a") == "a"
    main()
