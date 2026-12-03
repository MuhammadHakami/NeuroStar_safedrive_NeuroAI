"""Tele camera -> vehicles tracked over time -> tokens for the start memory (safedrive_vla/models/start_memory.py, tokens "box").

The stock detector judges each frame alone and finds 7-9 % of the cars 35-110 m away in fog (198, ground truth). Here it runs on the
contrast-restored frame and every detection down to score 0.05 goes to a tracker (BoxMOT OccluBoost, AGPL-3.0, vendored in
third_party/boxmot by scripts/setup.sh): a faint detection where a track is predicted is kept, a track lives through missed frames.
Same recordings: 25-40 px 0.10 -> 0.83, 40-80 px 0.08 -> 0.63, >= 80 px 0.86 -> 0.85 (fog); 40-80 px 0.78 -> 0.91 (night);
clear unchanged. 0.39 boxes per frame match no logged car (fog), so the tracks are evidence for the head, not a rule's trigger.
"""
import os, sys
from collections import deque

import cv2
import numpy as np

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party", "boxmot"))
from tools import box_tokens as BT
from team_code.cross_traffic import VEHICLE_LABELS

# tools/probes/tele_track.py: a track is born at 0.5 (0.3 doubles the boxes without a car for the same cars found); width / height up to 10
# (the default 1.49 is for pedestrians and dropped the near cars); no camera-motion or appearance model: the ego stands when this matters
OCCLU = dict(det_thresh=0.3, new_track_thresh=0.5, instant_confirm_thresh=0.6, track_low_thresh=0.1, aspect_ratio_thresh=1000.0, use_cmc=False, use_embeddings=False)
MIN_SCORE = 0.05


def clahe(rgb: np.ndarray, clip: float = 3.0) -> np.ndarray:
    """Local contrast of the lightness restored (fog and night flatten it)."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB); lab[:, :, 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(lab[:, :, 0]); return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def scored(detector, frame: np.ndarray) -> list:
    """(x1, y1, x2, y2, score) of the vehicles on the contrast-restored frame, down to MIN_SCORE."""
    t = detector.torch
    with t.no_grad():
        o = detector.model([t.from_numpy(clahe(frame)).to(detector.device).permute(2, 0, 1).float().div(255)])[0]
    return [(*map(float, b), float(s)) for b, l, s in zip(o["boxes"], o["labels"], o["scores"]) if int(l) in VEHICLE_LABELS and float(s) >= MIN_SCORE]


class TeleTracks:
    def __init__(self, detector=None):
        self.detector = detector; self.reset()

    def reset(self) -> None:
        from boxmot.trackers.occluboost.config import OccluBoostConfig
        from boxmot.trackers.occluboost.tracker import OccluBoost
        from boxmot.trackers.common.motion.kalman_filters.config import KalmanConfig
        # the motion model runs on the simulator's clock, not on a frame count: the agent updates at 10 Hz, recordings hold 10 or 20 Hz
        self.tracker, self.now, self.ticks = OccluBoost(OccluBoostConfig(**OCCLU), kalman=KalmanConfig(variable_dt=True)), [], deque(maxlen=BT.HIST)
        self.blank = np.zeros((BT.H, BT.W, 3), np.uint8)       # the tracker wants a frame; without camera-motion compensation it does not read it

    def track(self, detections: list, t: float) -> list:
        """detections (x1, y1, x2, y2, score) of the frame at time t (s) -> the tracks seen in it: (x1, y1, x2, y2, id)."""
        D = np.array([[*d[:4], d[4], 2] for d in detections], np.float32).reshape(-1, 6)
        self.now = [tuple(map(float, r[:5])) for r in np.asarray(self.tracker.update(D, self.blank, timestamp_s=float(t))).reshape(-1, 8)]
        return self.now

    def update(self, frame: np.ndarray, t: float) -> list:
        return self.track(scored(self.detector, frame), t)

    def tick(self, rank: str = "wide", cam: str = "tele") -> np.ndarray:
        """At the head's rate (4 Hz): the tokens of the tracks now, each with its last BT.HIST ticks -> [BT.K, 4 BT.HIST]."""
        self.ticks.append(list(self.now)); return BT.tokens(list(self.ticks), rank, cam)[-1]


if __name__ == "__main__":
    t = TeleTracks()
    for k in range(14):          # a car that comes nearer, faint for four frames, unseen for two: one track, and its token shows the growth
        w = 40 + 4 * k; s = 0.9 if k < 5 or k > 10 else 0.2
        out = t.track([] if k in (6, 7) else [(500 - w / 2, 150, 500 + w / 2, 150 + w * 0.8, s)], k * 0.1)
        assert (len(out) == 0) == (k in (6, 7)) and all(o[4] == 0 for o in out), (k, out)
        if k in (4, 8, 12): tok = t.tick()
    assert tok.shape == (BT.K, 4 * BT.HIST) and tok[0, 3] == 1 and tok[0, 11] == 1 and tok[0, 15] == 0 and tok[0, 1] > tok[0, 5] > tok[0, 9] and tok[1].sum() == 0, tok[:2]
    t.reset(); assert t.track([(100, 150, 140, 170, 0.2)], 0.0) == []          # a faint box on its own starts nothing
    g = np.full((BT.H, BT.W, 3), 120, np.uint8); g[100:140, 500:560] = 128; assert clahe(g)[100:140, 500:560].mean() - clahe(g)[:60].mean() > 8      # a faint patch stands out more than its 8 levels
    print("tele_tracks ok")
