"""When to start from standstill, from the video: the policy's own per-frame features (4 Hz) -> continuous-memory cell -> launch within 0.25 / 0.5 / 1 / 2.5 s.

Inputs: camera image, measured speed, the maneuver read from the instruction. The features come from the released weights (the second adapter is switched
off for this pass), with the prompt form the memory was trained on (tools/video_cache.py).
"""
from __future__ import annotations

import os, sys

import torch
from torch import nn

from safedrive_vla.models.cmm import CMM, Read

LAY = (12, 16, 20, 24)            # hidden states of the last prompt token
H = (1, 2, 4, 10)                 # horizons in frames of 0.25 s
REPO = os.environ.get("CMM_REPO", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "third_party", "continuous-memory-machines"))   # SakanaAI/continuous-memory-machines @ 2bdb6a4 (scripts/setup.sh)


class Sakana(nn.Module):
    """Their cell with their cross-attention read (models/base.py: CrossAttentionRecurrentModel), one tick per frame."""
    def __init__(self, kind, d, short=16, long=16):
        super().__init__(); sys.path.append(REPO); from models.base import CrossAttention; from models.cells.cmm import CrossAttentionContinuousMemoryMachine as M; from models.cells.ctm import CrossAttentionContinuousThoughtMachine as C
        self.cell = M(d, d, short, 0.0, long, 1, 4) if kind == "sakana_cmm" else C(d, d, short, 0.0); self.read = CrossAttention(d, d, 4)
        with torch.no_grad(): self(torch.zeros(1, 2, d), self.start(1))    # creates the lazy layers
    def start(self, b): return tuple(s.expand(b, *(-1,) * (s.ndim - 1)) for s in self.cell.initialize_state())
    def forward(self, tokens, st): return self.cell(self.read(st[-1], tokens)[0], st)


def looming(box):
    """[..., K, 16] track tokens (cx, width, bottom, seen at this tick and the three before, 4 Hz) -> [..., K, 18]: how soon each track is here, read
    from how fast its box grows (time to contact = width / growth), over 0.25 s and over 0.75 s. 0: not coming, 1: here now; 8 s and more count as 0.
    Without it no answer followed the gaps in a flow, with true boxes either (q5_box on y2 104 and 10)."""
    out = []
    for j in (1, 3):
        grow = box[..., 1] - box[..., 4 * j + 1]; known = (box[..., 3] > 0) & (box[..., 4 * j + 3] > 0) & (grow > 1e-3)
        out.append(torch.where(known, 1 - (j * 0.25 * box[..., 1] / grow.clamp(min=1e-3)) / 8, torch.zeros_like(grow)).clamp(0, 1))
    return torch.cat([box, torch.stack(out, -1)], -1)


class Net(nn.Module):
    def __init__(self, kind, d_in, use, d=128, n_out=len(H), tokmax=False, box_in=0, box_k=8, light_in=0, box_norm=False, wsp=False):
        """use: which tokens the memory reads. "read" the policy's last-token states, "all" also its 64 image tokens, "box" the tele camera's
        tracked vehicles only (tools/box_tokens.py: box_k tracks x box_in features), "all+box" everything."""
        super().__init__(); self.kind, self.use, self.tokmax, self.loom = kind, use, tokmax, box_in == 18; self.ts = slice(0, box_k) if use == "box" else slice(4, 68 + box_k * box_norm)     # the tokens scored one by one: tracks, or image tokens
        # box_norm: without it the track tokens entered at 1/30 of the image tokens' size and no answer moved when they were zeroed (q3_all_box, y2 104); with it they are also scored one by one
        if "box" in use: self.pb = nn.Sequential(nn.Linear(box_in, d), nn.GELU(), nn.Linear(d, d), *([nn.LayerNorm(d)] if box_norm else []))     # a set: no position, the features carry it
        if box_k > 8: self.cam = nn.Parameter(torch.zeros(1, box_k, d))     # two cameras' tracks: the first 8 slots tele, the last 8 the wide front view
        if light_in: self.pl = nn.Sequential(nn.Linear(light_in, d), nn.GELU(), nn.Linear(d, d), nn.LayerNorm(d))     # traffic-light boxes (team_code/lights.light_tokens): a set too
        self.pi, self.pr = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d)), nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d))
        self.pos = nn.Parameter(torch.randn(1, 64 + 4, d) * 0.02); self.aux = nn.Linear(2, d); self.cmd = nn.Embedding(8, d); self.drop = nn.Dropout(0.2)
        if "cmm" in kind or "ctm" in kind: self.cell = CMM(d) if kind == "cmm" else Sakana(kind, d)
        else: self.q, self.read, self.cell = nn.Parameter(torch.randn(1, d) * 0.02), Read(d), (nn.GRUCell(d, d) if kind == "gru" else nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.LayerNorm(d)))
        self.head = nn.Linear(d, n_out)
        # wsp: two urgencies of every track scored by weights that are written, not learned (write_wsp), and then trained on like the rest
        if wsp: self.wsp, self.box_k = nn.Linear(2, n_out), box_k
        if tokmax: self.tq, self.tw = nn.Linear(d, d), nn.Linear(d, n_out)     # one question embedding from the memory state, scored on every image token
    def out(self, o, t):
        """One answer per question. tokmax (arXiv:2611.27489 App. B): each image token is a candidate, scored w.GELU(token + question), strongest token wins."""
        if not self.tokmax: return self.head(o)
        s = self.tw(nn.functional.gelu(t[:, self.ts] + self.tq(o)[:, None]))
        if hasattr(self, "wsp"): s = torch.cat([s[:, :-self.box_k], s[:, -self.box_k:] + self.wsp(self._urgency)], 1) if s.shape[1] > self.box_k else s + self.wsp(self._urgency)
        return self.head(o) + s.amax(1)
    def write_wsp(self, hours: dict):
        """hours: answer index -> horizon s. Written weights (as team_code/looped_wsp.py writes its block): the answer 'a road user is here within h s'
        is yes when the strongest track's time to contact, read from its growth over 0.75 s, is below h; 8 s and more: any track that comes at all."""
        with torch.no_grad():
            self.wsp.weight.zero_(); self.wsp.bias.zero_()
            for j, h in hours.items(): self.wsp.weight[j, 1], self.wsp.bias[j] = 12.0, -12.0 * max(1 - h / 8, 0.1)
    def _loomed(self, box):
        l = looming(box) if self.loom or hasattr(self, "wsp") else box; self._urgency = l[..., 16:18]
        return l if self.loom else box
    def start(self, b): return self.cell.start(b) if hasattr(self.cell, "start") else self.pos.new_zeros(b, self.pos.shape[-1])
    def tokens(self, img, read, aux, cmd, box=None, light=None):
        x = ([] if self.use == "box" else [self.pr(read) + self.pos[:, 64:]]) + ([self.pi(img) + self.pos[:, :64]] if self.use in ("all", "all+box") else []) + ([self.pb(self._loomed(box)) + (self.cam if hasattr(self, "cam") else 0)] if "box" in self.use else []) + ([self.pl(light)] if hasattr(self, "pl") else []); return self.drop(torch.cat(x + [self.aux(aux)[:, None], self.cmd(cmd)[:, None]], 1))
    def forward(self, img, read, aux, cmd, st, box=None, light=None):
        t = self.tokens(img, read, aux, cmd, box, light)
        if hasattr(self.cell, "start"): o, st = self.cell(t, st)
        else:
            z = self.read(self.q.expand(len(t), -1), t)
            if self.kind == "gru": o = st = self.cell(z, st)
            else: o = self.cell(z)
        return self.out(o, t), st


def from_ckpt(ck) -> Net:
    """The network a saved head needs: its token kinds and answers are read from the weights."""
    sd = ck["sd"]; n = lambda k: sd[k].shape[1] if k in sd else 0
    return Net(ck["args"]["model"], ck["d_in"], ck["args"]["tokens"], n_out=sd["head.weight"].shape[0], tokmax="tw.weight" in sd, box_in=n("pb.0.weight"), light_in=n("pl.0.weight"), box_norm="pb.3.weight" in sd, wsp="wsp.weight" in sd, box_k=sd["cam"].shape[1] if "cam" in sd else 8)


class StartMemory:
    def __init__(self, model, processor, path: str, rollout_steps: int):
        ck = torch.load(path, map_location="cpu", weights_only=False); self.box, self.light, self.n = "pb.0.weight" in ck["sd"], "pl.0.weight" in ck["sd"], ck["sd"]["head.weight"].shape[0]; self.net = from_ckpt(ck).cuda(); self.net.load_state_dict(ck["sd"]); self.net.eval()
        self.m, self.p, self.K = model, processor, rollout_steps; T = processor.tokenizer; self.modes = [T.convert_tokens_to_ids(x) for x in ("<FALLBACK>", "<CAUTIOUS>", "<STRICT>")]
        self.core = model.vlm.base_model.model.model; self.reset()

    def reset(self): self.state = self.net.start(1)

    @torch.inference_mode()
    def features(self, image, speed: float, command: int):
        from team_code.agent_safedrive import TASK_PROMPT, world_block_text
        from safedrive_vla.data.simlingo_base import COMMAND_TEXT
        conv = [{"role": "user", "content": [{"type": "text", "text": f"Current speed: {round(max(speed, 0.0), 1)} m/s. Command: {COMMAND_TEXT[command]}. {TASK_PROMPT}" + world_block_text(self.K)}, {"type": "image"}]}]
        x = self.p(text=[self.p.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)], images=[image], return_tensors="pt").to("cuda"); cap, f0 = {}, self.core.get_image_features
        def tap(*a, **k): o = f0(*a, **k); cap["x"] = o.pooler_output if hasattr(o, "pooler_output") else o; return o
        keep, self.core.get_image_features = (self.m._target_points, self.m._world_tokens), tap; d = self.m.vlm.config.text_config.hidden_size; two = "speed" in getattr(self.m.vlm.base_model, "peft_config", {})
        if two: self.m.vlm.base_model.set_adapter("default")
        try:
            self.m._target_points, self.m._world_tokens = torch.zeros(1, 2, 2, device="cuda"), torch.zeros(1, self.K, d, device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = self.m.vlm(input_ids=x["input_ids"], attention_mask=x["attention_mask"], pixel_values=x["pixel_values"].to(torch.bfloat16), logits_to_keep=1, output_hidden_states=True)
        finally:
            self.core.get_image_features = f0; self.m._target_points, self.m._world_tokens = keep
            if two: self.m.vlm.base_model.set_adapter(["default", "speed"])
        z = cap["x"].float().view(4, 256, d).transpose(1, 2).view(4, d, 16, 16); img = torch.nn.functional.adaptive_avg_pool2d(z, 4).permute(0, 2, 3, 1).reshape(1, 64, d)
        l = o.logits[:, -1].float()[:, self.modes]; margin = float(torch.logsumexp(l[:, 1:], 1) - l[:, 0])
        return img, torch.stack([o.hidden_states[j][:, -1] for j in LAY], 1).float(), margin

    @torch.inference_mode()
    def step(self, image, speed: float, command: int, box=None, light=None):
        """Probabilities of a start within 0.25 / 0.5 / 1 / 2.5 s, and the mode token's log-odds. A head with 12 answers adds: a road user on the next
        15 m within 1 / 2 / 3.5 / 6 s, a start now meets one within 2 / 4 / 8 / 12 s. box: the tele tracks' tokens [K, F] for a head that reads them."""
        img, read, margin = self.features(image, speed, command)
        aux = torch.tensor([[max(speed, 0.0) / 5, min(max(margin, -10.0), 10.0) / 5]], device="cuda")
        z, self.state = self.net(img, read, aux, torch.tensor([command % 8], device="cuda"), self.state, torch.as_tensor(box, device="cuda")[None] if self.box else None, torch.as_tensor(light, device="cuda")[None] if self.light else None)
        return torch.sigmoid(z)[0].tolist(), margin


if __name__ == "__main__":
    b = torch.zeros(1, 2, 16); b[0, 0, [1, 5, 9, 13]] = torch.tensor([0.40, 0.36, 0.33, 0.30]); b[0, 0, [3, 7, 11, 15]] = 1; b[0, 1, [1, 5, 3, 7]] = torch.tensor([0.30, 0.31, 1.0, 1.0])
    l = looming(b); assert l.shape == (1, 2, 18) and abs(float(l[0, 0, 16]) - (1 - 2.5 / 8)) < 1e-4 and abs(float(l[0, 0, 17]) - (1 - 3.0 / 8)) < 1e-4 and not l[0, 1, 16:].any()   # 2.5 s and 3 s away; a shrinking box is not coming
    n = Net("gru", 8, "box", n_out=12, tokmax=True, box_in=18, box_norm=True, wsp=True); n.write_wsp({8: 2.0, 9: 4.0, 10: 8.0, 11: 12.0})
    with torch.no_grad(): n.tw.weight.zero_(); n.tw.bias.zero_(); n.head.weight.zero_(); n.head.bias.zero_()
    b2 = torch.cat([b, torch.zeros(1, 6, 16)], 1); z, _ = n(None, None, torch.zeros(1, 2), torch.zeros(1, dtype=torch.long), n.start(1), b2)
    assert z.shape == (1, 12) and z[0, 9] > 0 and z[0, 8] < 0 and z[0, 10] > 0 and not z[0, :8].abs().any()      # a track 3 s away: within 4 s yes, within 2 s no
    z0, _ = n(None, None, torch.zeros(1, 2), torch.zeros(1, dtype=torch.long), n.start(1), torch.zeros(1, 8, 16)); assert (z0[0, 8:] < 0).all()            # no track: nothing is coming
    print("start_memory ok")
