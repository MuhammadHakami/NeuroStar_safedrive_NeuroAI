"""Second LoRA adapter next to the released one (trained by tools/ft_fast.py; the released weights stay as they are)."""
from __future__ import annotations

import re

import torch


def add_adapter(model, path: str) -> str:
    from peft import LoraConfig
    sd = torch.load(path, map_location="cpu")
    layers = sorted({int(re.search(r"layers\.(\d+)\.", k)[1]) for k in sd})
    rank = next(v.shape[0] for k, v in sd.items() if "lora_A" in k)
    model.vlm.add_adapter("speed", LoraConfig(
        r=rank, lora_alpha=rank * 2, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
        target_modules=rf".*language_model\.layers\.({'|'.join(map(str, layers))})\.(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)"))
    model.vlm.base_model.set_adapter(["default", "speed"])
    own = {k for k, _ in model.named_parameters() if ".speed." in k}
    if own != set(sd):
        raise ValueError(f"adapter {path} does not fit: {len(own ^ set(sd))} names differ")
    model.load_state_dict(sd, strict=False)
    device = next(model.vlm.parameters()).device
    model.to(device).eval().requires_grad_(False)
    return f"rank {rank}, layers {layers[0]}-{layers[-1]}, {len(sd)} tensors"
