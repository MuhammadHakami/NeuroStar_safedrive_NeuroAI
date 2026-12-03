"""Action tokens a car can physically execute from its current speed, as a logits processor.

Training encodes a parked car seen by a shifted camera (half of the training frames) as a sideways jump, and the released model
repeats such tokens at standstill (docs/track3_progress.md, stage trace). Only the model's own output and the measured speed are used.
"""
from __future__ import annotations

import numpy as np
import torch
from transformers import LogitsProcessor

DT, ACCEL, BRAKE, SLIP, SLACK = 0.25, 5.0, 12.0, 0.45, 0.9      # s, m/s^2, m/s^2, tan of the largest direction change of one step, m/s (codebook resolution)
MAX_SPEED = 2.0                                                  # m/s: above it the offset only touches the first action, which the speed command does not read


def allowed(book: np.ndarray, v: float) -> np.ndarray:
    """bool per codebook entry (dx, dy, dyaw in m, rad over one 0.25 s step) at speed ``v``."""
    dx, dy = book[:, 0], book[:, 1]
    return (dx >= -0.01) & (np.abs(dy) <= 0.03 + SLIP * dx) & (dx / DT <= v + ACCEL * DT + SLACK) & (dx / DT >= v - BRAKE * DT - SLACK)


class Feasible(LogitsProcessor):
    """``speeds``: measured speed per row. Rows faster than MAX_SPEED are left alone."""

    def __init__(self, book: np.ndarray, start: int, speeds):
        self.book, self.start, self.speeds, self.n = np.asarray(book, np.float32), int(start), list(map(float, speeds)), len(book)

    def __call__(self, input_ids, scores):
        out = scores.clone()
        for r, v in enumerate(self.speeds):
            if v > MAX_SPEED: continue
            for t in input_ids[r, -12:].tolist():                # the prompt ends in text, so these are actions of this answer
                if self.start <= t < self.start + self.n: v = float(np.hypot(*self.book[t - self.start, :2])) / DT
            bad = torch.from_numpy(~allowed(self.book, v)).to(out.device)
            out[r, self.start:self.start + self.n][bad] = -float("inf")
        return out


if __name__ == "__main__":
    import pickle
    b = np.asarray(pickle.load(open("safedrive_vla/assets/action_codebook.pkl", "rb"))["codebook"], np.float32) if __import__("os").path.exists("safedrive_vla/assets/action_codebook.pkl") else np.array([[0, 0, 0], [1.74, .96, .59], [.1, 0, 0], [2.0, 0, 0]], np.float32)
    ok = allowed(b, 0.0); zero = np.hypot(b[:, 0], b[:, 1]) < 1e-6
    assert ok[zero].all() and all(allowed(b, v).any() for v in np.arange(0, 2.1, .1)); print(len(b), "entries,", int(ok.sum()), "allowed at 0 m/s,", int(allowed(b, 2.0).sum()), "at 2 m/s")
    s = torch.zeros(2, 10 + len(b)); s[:, 10:][:, ~ok] = 5.0; f = Feasible(b, 10, [0.0, 9.0]); o = f(torch.zeros(2, 3, dtype=torch.long), s)
    assert ok[int(o[0, 10:].argmax())] and torch.equal(o[1], s[1]) and torch.equal(o[0, :10], s[0, :10])
