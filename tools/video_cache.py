"""Video-level data: every 0.25 s frame around each standing spell of the expert routes, through the frozen released policy.

    python tools/video_cache.py          # database/video_cache/{tok,read}.npy + spells.pt (resumable)
    VC_OUT=database/video_cache_lb2 VC_DATA=database/simlingo/data/simlingo/training_1_scenario python tools/video_cache.py     # another part of the expert set
VC_OUT names the cache every tool reads (video_train, go_time, conflict_time, box_tokens); VC_DATA the routes it is built from (default: the index of
tools/finetune_speed_dropout.py). VC_MAX caps the frames (whole spells, in a fixed shuffled order), for a first pass while the GPU is shared.
VC_FOCUS=1 keeps the spells of the fault area only.
Per frame: image tokens after the projector, mean over a 4 x 4 grid per tile [64, 896]; hidden state of the last prompt token after layers 12, 16, 20, 24;
log-odds of the mode token. World tokens are zero: they do not change the decision (stage_trace.py knock: 0.06 of 4-7 log-odds).
"""
import glob, gzip, json, os, random, sys, time
from collections import defaultdict
import cv2, numpy as np, torch
from PIL import Image
sys.path[:0] = ["tools", "tools/probes", "."]
import finetune_speed_dropout as F
from stage_labels import conflict
OUT, PRE, POST, CAP, LAY = os.path.abspath(os.environ.get("VC_OUT", f"{F.ROOT}/database/video_cache")), 8, 6, 60, (12, 16, 20, 24)


def speeds(root):
    """measurements directory -> {frame: speed}, for every route below root that is complete on disk."""
    R = {}
    for d in sorted(glob.glob(f"{root}/**/measurements", recursive=True)):
        try: R[d] = {int(f[:4]): json.load(gzip.open(f"{d}/{f}", "rt"))["speed"] for f in sorted(os.listdir(d))}
        except (OSError, EOFError, ValueError): pass          # a route still being written
    return R


def spells():
    R = defaultdict(dict)
    if os.environ.get("VC_DATA"): R = speeds(os.path.abspath(os.environ["VC_DATA"]))
    else:
        for (p, s), r, v, _ in json.load(open(F.CACHE)): R[p][s] = v
    out = []
    for p in sorted(R):
        S = sorted(R[p]); c = []
        for s in S + [10 ** 6]:
            if s in R[p] and R[p][s] < F.STILL and (not c or s == c[-1] + 1): c.append(s); continue
            if len(c) >= 2:
                a, b = max(S[0], c[0] - PRE, c[-1] - CAP), min(S[-1], c[-1] + POST)
                out.append(dict(path=p, frames=list(range(a, b + 1)), first=c[0], last=c[-1], launch=c[-1] + 2 <= S[-1] and R[p].get(c[-1] + 2, 0) > F.STILL, test=F.held_out(os.path.dirname(p))))
            c = [s] if s in R[p] and R[p][s] < F.STILL else []
    out = [s for s in out if all(os.path.exists(f"{s['path'].replace('measurements', 'rgb')}/{f:04}.jpg") for f in s["frames"])]     # tools/expert_stream.py keeps the images around standing frames only
    if os.environ.get("VC_FOCUS"):          # the fault area only: the start at a junction manoeuvre or around an obstacle (as tools/video_train.py --focus)
        m = lambda s, f: json.load(gzip.open(f"{s['path']}/{f:04}.json.gz", "rt")); out = [s for s in out if m(s, s["first"]).get("changed_route") or m(s, s["first"])["command"] in (1, 2, 3) or m(s, s["last"])["command"] in (1, 2, 3)]
    if os.environ.get("VC_MAX"):
        random.Random(0).shuffle(out); n = 0; out = [s for s in out if (n := n + len(s["frames"])) <= int(os.environ["VC_MAX"])]
    return out


class Frames(torch.utils.data.Dataset):
    def __init__(self, items, proc, K): self.items, self.proc, self.K = items, proc, K
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        from team_code.agent_safedrive import TASK_PROMPT, world_block_text
        from safedrive_vla.data.simlingo_base import COMMAND_TEXT
        cv2.setNumThreads(0); p, f = self.items[i]; m = json.load(gzip.open(f"{p}/{f:04}.json.gz", "rt")); bx = json.load(gzip.open(f"{p.replace('measurements', 'boxes')}/{f:04}.json.gz", "rt"))
        im = cv2.imread(f"{p.replace('measurements', 'rgb')}/{f:04}.jpg"); im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB); im = im[: int(im.shape[0] - (im.shape[0] * 4.8) // 16)]
        conv = [{"role": "user", "content": [{"type": "text", "text": f"Current speed: {round(m['speed'], 1)} m/s. Command: {COMMAND_TEXT[m['command']]}. {TASK_PROMPT}" + world_block_text(self.K)}, {"type": "image"}]}]
        x = self.proc(text=[self.proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)], images=[Image.fromarray(im)], return_tensors="pt")
        L = [b["state"] for b in bx if b["class"] == "traffic_light" and b["affects_ego"] and b["distance"] < 40]; hit, lead = conflict(bx, m["route"])
        return dict(ids=x["input_ids"][0], px=x["pixel_values"], i=i, lab=dict(v=m["speed"], cmd=m["command"], light="red" if L and L[0] in ("Red", "Yellow") else "green" if L else "none", conflict=hit, lead=lead, walker=m["walker_hazard"] or m["walker_close"], light_hazard=m["light_hazard"], vehicle=m["vehicle_hazard"], junction=m["junction"]))


def main():
    torch.cuda.set_per_process_memory_fraction(0.15); os.makedirs(OUT, exist_ok=True); S = torch.load(f"{OUT}/spells.pt", weights_only=False) if os.path.exists(f"{OUT}/spells.pt") else spells(); torch.save(S, f"{OUT}/spells.pt")     # fixed at the first call: the label tools can run while the features are computed, and a resumed run sees the same frames
    items = [(s["path"], f) for s in S for f in s["frames"]]; print(len(S), "spells,", sum(s["launch"] for s in S), "with a launch,", len(items), "frames", flush=True)
    model, proc, cfg = F.load(); K = int(cfg.model.world_model.rollout_steps); d = model.vlm.config.text_config.hidden_size; T = proc.tokenizer; img = model.vlm.config.image_token_id
    modes = [T.convert_tokens_to_ids(x) for x in ("<FALLBACK>", "<CAUTIOUS>", "<STRICT>")]; core = model.vlm.base_model.model.model
    new = not os.path.exists(f"{OUT}/done.npy") or len(np.load(f"{OUT}/done.npy")) != len(items); mode = "w+" if new else "r+"
    tok = np.lib.format.open_memmap(f"{OUT}/tok.npy", mode, np.float16, (len(items), 64, d) if new else None); read = np.lib.format.open_memmap(f"{OUT}/read.npy", mode, np.float16, (len(items), len(LAY), d) if new else None)
    marg = np.lib.format.open_memmap(f"{OUT}/margin.npy", mode, np.float32, (len(items),) if new else None); done = np.zeros(len(items), bool) if new else np.load(f"{OUT}/done.npy"); lab = {} if new else torch.load(f"{OUT}/lab.pt", weights_only=False)
    todo = [i for i in range(len(items)) if not done[i]]; dl = torch.utils.data.DataLoader(torch.utils.data.Subset(Frames(items, proc, K), todo), batch_size=16, num_workers=8, collate_fn=list, prefetch_factor=3); t0, n = time.time(), 0
    for B in dl:
        L = max(len(b["ids"]) for b in B); ids = torch.stack([torch.cat([torch.full((L - len(b["ids"]),), T.pad_token_id), b["ids"]]) for b in B]).cuda(); px = torch.cat([b["px"] for b in B]).cuda().to(torch.bfloat16); cap = {}
        f0 = core.get_image_features
        def tap(*a, **k): o = f0(*a, **k); cap["x"] = o.pooler_output if hasattr(o, "pooler_output") else o; return o
        core.get_image_features = tap
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            model._target_points = torch.zeros(len(B), 2, 2, device="cuda"); model._world_tokens = torch.zeros(len(B), K, d, device="cuda")
            o = model.vlm(input_ids=ids, attention_mask=(ids != T.pad_token_id).long(), pixel_values=px, logits_to_keep=1, output_hidden_states=True)
        core.get_image_features = f0; x = cap["x"].float().view(len(B) * 4, 256, d).transpose(1, 2).view(len(B) * 4, d, 16, 16); x = torch.nn.functional.adaptive_avg_pool2d(x, 4).permute(0, 2, 3, 1).reshape(len(B), 64, d).half().cpu().numpy()
        l = o.logits[:, -1].float()[:, modes]; m = (torch.logsumexp(l[:, 1:], 1) - l[:, 0]).cpu().numpy(); r = torch.stack([o.hidden_states[j][:, -1] for j in LAY], 1).float().half().cpu().numpy()
        for k, b in enumerate(B): tok[b["i"]], read[b["i"]], marg[b["i"]], done[b["i"]] = x[k], r[k], m[k], True; lab[b["i"]] = b["lab"]
        n += len(B)
        if n % 1600 == 0: np.save(f"{OUT}/done.npy", done); torch.save(lab, f"{OUT}/lab.pt"); print(n, "of", len(todo), f"{time.time()-t0:.0f} s", flush=True)
    tok.flush(); read.flush(); marg.flush(); np.save(f"{OUT}/done.npy", done); torch.save(lab, f"{OUT}/lab.pt"); torch.save(S, f"{OUT}/spells.pt"); print("VIDEO_CACHED", n, f"{time.time()-t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
