"""The word STOP painted on the road: front frame -> ground plane (fixed scale) -> template match.

The released model does not answer to it (194, 203: 8 m/s planned over the text). The template is the right half ("OP") of one
clear view from a recording of 194: the other half is often under a reflection (203). Text and stop line have one size in the
simulator's towns. A text stands still on the road while the ego drives over TRAVEL_M; a reflection or the bonnet does not.
48 recordings, every 5th tick: both texts' routes found, one other alarm (16: 3 frames). No map, no position.
"""
import math
from pathlib import Path

import cv2
import numpy as np

RES, X0, X1, Y = 0.04, 6.0, 16.0, 3.0      # m per cell; ground patch in the ego frame: x forward, +-y to the sides
SCORE, FRAMES, TRAVEL_M, SAME_M, LANE_M = 0.55, 8, 2.0, 0.4, 1.6
LINE_M, FRONT_M, BRAKE = 2.5, 2.75, 2.0    # stop line beyond the centre of the text; ego centre to its front + 0.3 m; m/s^2
TEXT = np.clip(np.load(Path(__file__).with_name("stop_mark.npy")), -1.5, 1.5)
TEMPLATE = TEXT[:, TEXT.shape[1] // 2:]


def local_contrast(gray: np.ndarray) -> np.ndarray:
    g = gray.astype(np.float32)
    mean = cv2.GaussianBlur(g, (0, 0), 12)
    return (g - mean) / (np.sqrt(cv2.GaussianBlur((g - mean) ** 2, (0, 0), 12)) + 3.0)


class StopMark:
    def __init__(self, size, focal, cam_x, cam_z):
        xs, ys = np.arange(X1, X0, -RES), np.arange(-Y, Y, RES)
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        d = gx - cam_x
        self.maps = ((size[0] / 2.0 + focal * gy / d).astype(np.float32), (size[1] / 2.0 + focal * cam_z / d).astype(np.float32))
        self.seen, self.line, self.done = [], None, []     # sightings (odometry), where the text to obey is, texts already obeyed

    def find(self, frame):
        """(score, x, y) of the best match, ego frame, centre of the text. frame: RGB."""
        ground = cv2.remap(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), *self.maps, cv2.INTER_LINEAR)
        _, score, _, (c, r) = cv2.minMaxLoc(cv2.matchTemplate(np.clip(local_contrast(ground), -1.5, 1.5), TEMPLATE, cv2.TM_CCOEFF_NORMED))
        return score, X1 - (r + TEMPLATE.shape[0] / 2.0) * RES, -Y + (c + TEMPLATE.shape[1] / 2.0 - TEXT.shape[1] / 4.0) * RES

    def speed_limit(self, found, xy, rot, speed):
        """m/s at most now (inf: no text ahead). One stop per text, then it is passed."""
        score, x, y = found
        if score > SCORE and abs(y) < LANE_M:
            p = xy + rot @ np.array([x, y])
            if all(np.linalg.norm(p - q) > 6.0 for q in self.done):
                self.seen = self.seen[-60:] + [(p, xy)]
                same = [(q, at) for q, at in self.seen if np.linalg.norm(q - p) < SAME_M]
                if len(same) >= FRAMES and np.linalg.norm(same[0][1] - xy) >= TRAVEL_M:
                    self.line = np.mean([q for q, _ in same], axis=0)
        if self.line is None:
            return math.inf
        left = float((rot.T @ (self.line - xy))[0]) + LINE_M - FRONT_M     # m the ego may still drive
        if speed < 0.05 and left < 1.0 or left < -4.0:
            self.done, self.line, self.seen = self.done + [self.line], None, []
            return math.inf
        return 0.0 if left < 0.15 else math.sqrt(2.0 * BRAKE * left)


def demo():
    m, I = StopMark((1024, 512), 358.5, -1.5, 2.0), np.eye(2)
    xy, v, lim = np.zeros(2), 3.5, []
    for t in range(200):        # a text 10 m ahead: the ego stops with its front short of the line (12.5 m), once, and drives on
        x = 10.0 - xy[0]
        limit = m.speed_limit((0.8 if 7.0 < x < 13.0 else 0.1, x, 0.0), xy, I, v)
        v = max(0.0, min(v + 0.1, limit, 3.5)) if limit > 0 else 0.0
        lim.append((xy[0], v))
        xy = xy + [v * 0.05, 0.0]
    stop = [x for x, v in lim if v < 0.05]
    assert stop and 9.0 < stop[0] + 2.45 < 12.5 and xy[0] > 15.0 and len(m.done) == 1, (stop[:1], xy, m.done)
    for k in range(40):     # the other lane's text; a match that moves with the ego
        at = xy + [0.15 * k, 0.0]
        assert m.speed_limit((0.9, 10.0 - 0.15 * k, 2.5), at, I, 3.0) == m.speed_limit((0.9, 10.0, 0.0), at, I, 3.0) == math.inf


if __name__ == "__main__":
    demo()
